"""Reproducible offline evaluation on *existing* graded model outcomes.

Training, probability calibration, risk calibration, and final evaluation use
disjoint prompt groups. Actual test costs are used only for evaluation; routing
uses estimated costs learned from training rows. Guarantees concern the
nonnegative degradation event on IID tasks from the calibration
distribution, not unseen providers, distribution shifts, or arbitrary tenants.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import os
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tine.artifacts import experiment_output
from tine.calibration import LOSSES, _integer, calibrate, evaluate, minimum_risk_tasks
from tine.data import outcome_json_lines, validate_outcomes, write_outcomes
from tine.latency import LATENCY_SCOPE, benchmark_routing
from tine.routing import METHODS, RULES, Router, relative_scores, route_indices, router_seed

SPLITS = ("train", "score_calibration", "risk_calibration", "test")
DEFAULT_THRESHOLDS = tuple(np.linspace(0, 1, 21))


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def split_tasks(tasks: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Group identical prompts within a tenant, including different task IDs."""
    seed = _integer(seed, "seed")
    tasks = tasks.copy()
    if not all(isinstance(tenant, str) and tenant.strip() for tenant in tasks["tenant"]):
        raise ValueError("tenant must contain nonempty strings")
    # Concatenated tenant tables can share row labels. Use unique positions
    # for assignment so one tenant cannot overwrite another tenant's split.
    original_index = tasks.index
    tasks.index = pd.RangeIndex(len(tasks))
    tasks["prompt_hash"] = tasks.prompt.map(prompt_hash)
    tasks["split"] = ""
    for tenant, group in tasks.groupby("tenant", sort=True, observed=True):
        hashes = sorted(group.prompt_hash.unique())
        if len(hashes) < 8:
            raise ValueError(f"Tenant {tenant!r} needs at least 8 distinct prompts for four disjoint splits")
        rng = np.random.default_rng(seed)
        hashes = rng.permutation(hashes).tolist()
        n = len(hashes)
        counts = [max(1, int(n * fraction)) for fraction in (0.5, 0.15, 0.2)]
        counts.append(n - sum(counts))
        mapping = {}
        offset = 0
        for name, count in zip(SPLITS, counts, strict=True):
            mapping.update(dict.fromkeys(hashes[offset:offset + count], name))
            offset += count
        tasks.loc[group.index, "split"] = group.prompt_hash.map(mapping)
    tasks.index = original_index
    return tasks


def complete_tasks(frame: pd.DataFrame, frontier: str):
    """Drop entire incomplete tasks, report exclusions; never impute outcomes."""
    frame = validate_outcomes(frame)
    tasks = frame.drop_duplicates(["tenant", "task_id"])[
        ["tenant", "task_id", "prompt", "task_type"]
    ].copy()
    accepted, excluded = [], []
    for tenant, rows in frame.groupby("tenant", sort=True):
        models = set(rows.model)
        if frontier not in models:
            raise ValueError(f"Frontier {frontier!r} is absent from tenant {tenant!r}")
        for task_id, task_rows in rows.groupby("task_id", sort=True):
            missing = sorted(models.difference(task_rows.model))
            pending = int(task_rows.success.isna().sum())
            if missing or pending:
                excluded.append({"tenant": tenant, "task_id": task_id,
                                 "reason": "missing_models" if missing else "pending_only",
                                 "missing_models": missing, "pending_outcomes": pending})
            else:
                accepted.append((tenant, task_id))
    keys = set(accepted)
    keep = [(tenant, task_id) in keys for tenant, task_id in zip(tasks.tenant, tasks.task_id)]
    tasks = tasks.loc[keep].sort_values(["tenant", "task_id"]).reset_index(drop=True)
    if tasks.empty:
        raise ValueError("No complete graded tasks remain; supply overlapping known outcomes for every model")
    # Copied prompts must not inflate the number of independent observations.
    # The representative is selected by ID, without reading outcomes or costs.
    prompts = tasks.groupby(["tenant", "prompt"], sort=False)
    if prompts.task_type.nunique().gt(1).any():
        raise ValueError("Identical tenant prompts have conflicting task types")
    retained = prompts.task_id.transform("first")
    copied = tasks.task_id != retained
    for row in tasks.loc[copied].itertuples():
        excluded.append({"tenant": row.tenant, "task_id": row.task_id,
                         "reason": "duplicate_prompt", "retained_task_id": retained.at[row.Index],
                         "missing_models": [], "pending_outcomes": 0})
    tasks = tasks.loc[~copied].reset_index(drop=True)
    frame = frame.merge(tasks[["tenant", "task_id"]], on=["tenant", "task_id"], validate="many_to_one")
    return frame, tasks, excluded


def task_coverage(tasks, excluded):
    """Count each input tenant/task ID once, including tasks with several missing grades."""
    counts = {"missing_models": 0, "pending_only": 0, "duplicate_prompt": 0}
    for item in excluded:
        counts[item["reason"]] += 1
    return {"input_tasks": len(tasks) + len(excluded), "complete_tasks": len(tasks),
            "excluded_tasks": len(excluded), "excluded_by_reason": counts}


def task_coverage_note(summary):
    """Describe the same exclusions in router and cascade reports."""
    note = f"Retained {summary['complete_tasks']} of {summary['input_tasks']} input tasks."
    if not summary["excluded_tasks"]:
        return note
    counts = summary["excluded_by_reason"]
    duplicates = counts["duplicate_prompt"]
    return (f"{note} Excluded {summary['excluded_tasks']} ({counts['missing_models']} with missing model rows, "
            f"{counts['pending_only']} with all model rows but pending grades, "
            f"{duplicates} duplicate prompt{'s' if duplicates != 1 else ''}). See `excluded.json` for task IDs.")


def preflight(frame, frontier, *, epsilon=0.02, delta=0.05, seed=42, loss="degradation"):
    """Check overlap and calibration sample sizes before fitting any router."""
    seed = router_seed(seed)
    _, tasks, excluded = complete_tasks(frame, frontier)
    tasks = split_tasks(tasks, seed)
    groups = (
        tasks.groupby(["tenant", "task_type", "split"]).size()
        .unstack(fill_value=0).reindex(columns=list(SPLITS), fill_value=0)
        .reset_index().to_dict(orient="records")
    )
    # Fixed-sequence testing over thresholds: only groups x methods need Bonferroni.
    comparisons = len(groups) * len(METHODS)
    minimum = minimum_risk_tasks(epsilon, delta, comparisons, loss=loss)
    for group in groups:
        group["enough_risk_tasks_at_zero_degradations"] = (
            minimum is not None and group["risk_calibration"] >= minimum
        )
    return {
        "frontier": frontier, "epsilon": epsilon, "delta": delta, "seed": seed,
        "thresholds_in_grid": len(DEFAULT_THRESHOLDS), "comparisons": comparisons,
        "loss": loss,
        "risk_task_assumption": "zero degradations and zero gains" if loss == "net" else "zero degradations",
        "minimum_risk_tasks_at_zero_degradations": minimum,
        **task_coverage(tasks, excluded), "groups": groups, "excluded": excluded,
    }


def _embedding_array(archive, name: str) -> np.ndarray:
    # NumPy resolves both "name" and "name.npy" under the same lookup key.
    # Check the full member list before indexing can hide a conflicting copy.
    if archive.files.count(name) != 1:
        raise ValueError(f"Embedding NPZ must contain exactly one {name} array")
    values = archive[name]
    if not isinstance(values, np.ndarray):
        raise ValueError(f"Embedding NPZ member {name} must be a NumPy array")
    return values


def load_embeddings(path: str | Path, tasks: pd.DataFrame) -> dict:
    """Load data-only NPZ; bind every vector to tenant/task and prompt digest."""
    required = {(str(row.tenant), str(row.task_id)) for row in tasks.itertuples()}
    blob = np.load(path, allow_pickle=False)
    if not isinstance(blob, np.lib.npyio.NpzFile):
        raise ValueError("Expected an NPZ archive of embedding arrays")
    with blob:
        tenants = _embedding_array(blob, "tenants").astype(str)
        ids = _embedding_array(blob, "task_ids").astype(str)
        hashes = _embedding_array(blob, "prompt_hashes").astype(str)
        vectors = _embedding_array(blob, "embeddings")
        if any(values.ndim != 1 for values in (tenants, ids, hashes)):
            raise ValueError("Embedding metadata must contain one-dimensional arrays")
        if (vectors.ndim != 2 or vectors.dtype.kind not in "iuf"
                or not np.isfinite(vectors).all() or vectors.shape[1] == 0):
            raise ValueError("Embeddings must be a finite, nonempty 2D real numeric array")
        if not (len(tenants) == len(ids) == len(hashes) == len(vectors)):
            raise ValueError("Embedding metadata lengths differ")
        lookup, digest, seen = {}, {}, set()
        for tenant, task_id, sha, vector in zip(tenants, ids, hashes, vectors, strict=True):
            key = (tenant, task_id)
            if key in seen:
                raise ValueError(f"Duplicate embedding key {key}")
            seen.add(key)
            if key in required:
                lookup[key], digest[key] = vector.copy(), sha
    for row in tasks.itertuples():
        key = (str(row.tenant), str(row.task_id))
        if key not in lookup or digest[key] != prompt_hash(row.prompt):
            raise ValueError(f"Missing or stale prompt embedding for {key}")
    return lookup


def matrix(frame, tasks, models, column, *, boolean=False):
    pivot = frame.pivot(index=["tenant", "task_id"], columns="model", values=column)
    keys = pd.MultiIndex.from_frame(tasks[["tenant", "task_id"]])
    values = pivot.reindex(index=keys, columns=models)
    if values.isna().any().any():
        raise ValueError(f"Missing {column} in selected task matrix")
    return values.to_numpy(dtype=bool if boolean else float)


def embedding_fingerprint(lookup, tasks):
    """Identify the validated feature values used by this experiment.

    Canonical task ordering and little-endian float64 values make the digest
    independent of archive compression, row order, and unused feature rows.
    Values use the same floating-point representation as the CPU router.
    """
    digest = hashlib.sha256(b"tine-embedding-features-v1\n")
    for row in tasks.sort_values(["tenant", "task_id"]).itertuples():
        vector = np.asarray(lookup[(row.tenant, row.task_id)], dtype="<f8")
        identity = [row.tenant, row.task_id, prompt_hash(row.prompt), vector.size]
        digest.update(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
        digest.update(vector.tobytes(order="C"))
    return digest.hexdigest()


def _json(value):
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_experiment(frame, frontier, output, *, epsilon=0.02, delta=0.05, seed=42,
                   embeddings=None, thresholds=None, synthetic=False, latency_samples=0,
                   rule="absolute", loss="degradation"):
    seed = router_seed(seed)
    if isinstance(latency_samples, bool) or not isinstance(latency_samples, int) or latency_samples < 0:
        raise ValueError("latency_samples must be a nonnegative integer")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}")
    frame = validate_outcomes(frame)
    save_synthetic_outcomes = synthetic
    synthetic = bool(synthetic or any(
        column in frame and frame[column].eq("synthetic").any()
        for column in ("cost_source", "success_label_source")
    ))
    with experiment_output(output) as staged:
        if save_synthetic_outcomes:
            write_outcomes(frame, staged / "synthetic-outcomes.jsonl")
        return _run_experiment(frame, frontier, staged, epsilon=epsilon, delta=delta,
                               seed=seed, embeddings=embeddings, thresholds=thresholds,
                               synthetic=synthetic, latency_samples=latency_samples,
                               rule=rule, loss=loss)


def _run_experiment(frame, frontier, output, *, epsilon, delta, seed,
                    embeddings, thresholds, synthetic, latency_samples,
                    rule="absolute", loss="degradation"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    thresholds = DEFAULT_THRESHOLDS if thresholds is None else list(thresholds)
    frame, tasks, excluded = complete_tasks(frame, frontier)
    tasks = split_tasks(tasks, seed)
    lookup = load_embeddings(embeddings, tasks) if embeddings else None
    embedding_sha256 = embedding_fingerprint(lookup, tasks) if lookup else None
    group_count = tasks[["tenant", "task_type"]].drop_duplicates().shape[0]
    family_size = group_count * len(METHODS)
    all_metrics, group_metrics, calibrations, decisions, curves = [], [], [], [], []
    latency_results = []
    # An upstream split is provenance; training uses our independently assigned
    # partitions. Keep the original frame intact for its dataset fingerprint.
    split_rows = frame.drop(columns="split", errors="ignore").merge(
        tasks[["tenant", "task_id", "split"]], on=["tenant", "task_id"], validate="many_to_one"
    )
    for tenant, tenant_tasks in tasks.groupby("tenant", sort=True):
        partitions = {name: tenant_tasks.loc[tenant_tasks.split == name].copy() for name in SPLITS}
        rows = split_rows.loc[split_rows.tenant == tenant]
        # Router copies its inputs. Avoid copying every tenant's vectors for
        # each fit, and never pass another tenant's features to this instance.
        tenant_lookup = ({(tenant, row.task_id): lookup[(tenant, row.task_id)]
                          for row in tenant_tasks.itertuples()} if lookup is not None else None)
        router = Router(frontier, seed=seed, embedding_lookup=tenant_lookup).fit(
            rows.loc[rows.split == "train"], rows.loc[rows.split == "score_calibration"])
        models = router.model_names
        frontier_index = models.index(frontier)
        risk_tasks, test_tasks = partitions["risk_calibration"], partitions["test"]
        risk_outcomes = matrix(rows, risk_tasks, models, "success", boolean=True)
        test_outcomes = matrix(rows, test_tasks, models, "success", boolean=True)
        observed_costs = matrix(rows, test_tasks, models, "cost_usd")
        risk_costs, test_costs = router.estimated_costs(risk_tasks), router.estimated_costs(test_tasks)
        choices = {"frontier": np.full(len(test_tasks), frontier_index),
                   "random": np.random.default_rng(seed).integers(len(models), size=len(test_tasks))}
        oracle_costs = np.where(test_outcomes, observed_costs, np.inf)
        oracle = oracle_costs.argmin(axis=1)
        oracle[~test_outcomes.any(axis=1)] = frontier_index
        choices["oracle"] = oracle
        method_timings = {}
        request_timings = {}
        policies_by_method = {}
        # Independent test labels/costs are never used in policy selection.
        for method in METHODS:
            risk_scores = router.predict_scores(risk_tasks, method=method)
            started = time.perf_counter()
            test_scores = router.predict_scores(test_tasks, method=method)
            method_timings[method] = (time.perf_counter() - started) / len(test_tasks) * 1000
            if rule == "relative":
                # Compare each model with the frontier's own predicted success.
                risk_scores = relative_scores(risk_scores, frontier_index)
                test_scores = relative_scores(test_scores, frontier_index)
            chosen = np.full(len(test_tasks), frontier_index)
            policies = {}
            for task_type in sorted(tenant_tasks.task_type.unique()):
                risk_mask = (risk_tasks.task_type == task_type).to_numpy()
                test_mask = (test_tasks.task_type == task_type).to_numpy()
                result = calibrate(risk_scores[risk_mask], risk_costs[risk_mask],
                                   risk_outcomes[risk_mask], frontier_index,
                                   thresholds, epsilon, delta, family_size, loss=loss)
                calibrations.append({"tenant": tenant, "task_type": task_type,
                                     "method": method, **result})
                policies[task_type] = result
                if test_mask.any():
                    chosen[test_mask] = route_indices(
                        test_scores[test_mask], test_costs[test_mask],
                        1.0 if result["tau"] is None else result["tau"], frontier_index,
                        force_frontier=result["force_frontier"])
            choices[method] = chosen
            policies_by_method[method] = policies
            if latency_samples:
                measured = benchmark_routing(router, test_tasks, policies, method,
                                             samples=latency_samples, seed=seed, rule=rule)
                latency_results.append(measured)
                request_timings[method] = measured
            for tau in thresholds:
                policy = route_indices(test_scores, test_costs, tau, frontier_index)
                curves.append({"tenant": tenant, "method": method, "tau": tau,
                               **evaluate(policy, test_outcomes, observed_costs, frontier_index)})
        for method, policy in choices.items():
            metrics = evaluate(policy, test_outcomes, observed_costs, frontier_index)
            timing = request_timings.get(method, {})
            all_metrics.append({"tenant": tenant, "method": method,
                                "batch_prediction_ms_per_task": method_timings.get(method),
                                "routing_latency_samples": timing.get("samples", 0),
                                "routing_p50_ms": timing.get("p50_ms"),
                                "routing_p99_ms": timing.get("p99_ms"), **metrics})
            for task_type in sorted(test_tasks.task_type.unique()):
                mask = (test_tasks.task_type == task_type).to_numpy()
                group = evaluate(policy[mask], test_outcomes[mask], observed_costs[mask], frontier_index)
                if method in policies_by_method:
                    frozen = policies_by_method[method][task_type]
                    observed = group["quality_loss" if loss == "net" else "degradation_rate"]
                    group.update(force_frontier=frozen["force_frontier"],
                                 calibration_upper_bound=None if frozen["force_frontier"] else frozen["upper_bound"],
                                 held_out_loss=observed, over_epsilon=observed > frozen["epsilon"])
                group_metrics.append({"tenant": tenant, "task_type": task_type, "method": method, **group})
            for i, row in enumerate(test_tasks.itertuples()):
                decisions.append({"tenant": tenant, "task_id": row.task_id,
                                  "task_type": row.task_type, "method": method,
                                  "model": models[policy[i]],
                                  "success": bool(test_outcomes[i, policy[i]]),
                                  "cost_usd": float(observed_costs[i, policy[i]]),
                                  "frontier_success": bool(test_outcomes[i, frontier_index])})
    provenance = hashlib.sha256()
    for line in outcome_json_lines(frame.sort_values(["tenant", "task_id", "model"])):
        provenance.update(line.encode("utf-8"))
    summary = {"schema_version": 1, "synthetic": synthetic, "seed": seed,
               "frontier": frontier, "epsilon": epsilon, "delta": delta,
               "rule": rule, "loss": loss,
               "feature_source": "supplied_embeddings" if lookup else "train_only_tfidf",
               "embedding_sha256": embedding_sha256,
               "embedding_fingerprint_format": "tine-embedding-features-v1" if lookup else None,
               "dataset_sha256": provenance.hexdigest(), **task_coverage(tasks, excluded),
               "family_size": family_size,
               "latency_samples_requested": latency_samples,
               "metrics": all_metrics, "group_metrics": group_metrics,
               "split_counts": tasks.groupby(["tenant", "split"]).size().reset_index(name="tasks").to_dict(orient="records"),
               "software_versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")},
               "scope": "Offline benchmark only; no production or distribution-shift guarantee.",
               "baseline_note": "cluster is an Avengers-style heuristic, not a reproduction of Avengers-Pro; oracle uses hindsight.",
               "latency_note": LATENCY_SCOPE if latency_samples else "Only batch prediction time divided by tasks was measured; per-request p50/p99 were not measured."}
    if latency_samples:
        latency_report = {
            "schema_version": 1, "synthetic": synthetic, "scope": LATENCY_SCOPE,
            "rule": rule, "loss": loss,
            "environment": {"system": platform.system(), "machine": platform.machine(),
                            "python": platform.python_version(), "logical_cpus": os.cpu_count()},
            "results": latency_results,
        }
        (output / "routing-latency.json").write_text(json.dumps(_json(latency_report), indent=2, allow_nan=False) + "\n")
    (output / "summary.json").write_text(json.dumps(_json(summary), indent=2, allow_nan=False) + "\n")
    (output / "calibration.json").write_text(json.dumps(_json(calibrations), indent=2, allow_nan=False) + "\n")
    (output / "excluded.json").write_text(json.dumps(_json(excluded), indent=2) + "\n")
    tasks.drop(columns="prompt").to_csv(output / "splits.csv", index=False)
    pd.DataFrame(decisions).to_csv(output / "decisions.csv", index=False)
    metrics_frame = pd.DataFrame(all_metrics)
    curve_frame = pd.DataFrame(curves)
    if curve_frame.empty:
        curve_frame = metrics_frame.iloc[:0].drop(columns=[
            "batch_prediction_ms_per_task", "routing_latency_samples", "routing_p50_ms", "routing_p99_ms",
        ])
        curve_frame.insert(2, "tau", pd.Series(dtype=float))
    curve_frame.to_csv(output / "curves.csv", index=False)
    metrics_frame.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(group_metrics).to_csv(output / "group-metrics.csv", index=False)
    _plot(output, all_metrics, synthetic, curve_frame)
    evaluated = [row for row in group_metrics if "over_epsilon" in row]
    exceeded = sum(row["over_epsilon"] for row in evaluated)
    fallbacks = sum(row["force_frontier"] for row in evaluated)
    loss_label = "net accuracy loss" if loss == "net" else "degradation rate"
    report = ["# Tine offline report", "", "Contains SYNTHETIC outcomes — not benchmark evidence." if synthetic else "Existing graded outcomes; held-out test split.", "",
              task_coverage_note(summary),
              f"Frontier: `{frontier}`. Epsilon: {epsilon}. Delta: {delta}. Rule: {rule}. Loss: {loss}.", "",
              *((["Relative rule: a model is eligible when its predicted success, compared with the frontier's own, clears the threshold (0.5 = as likely as the frontier).", ""]
                 if rule == "relative" else [])
                + (["Net loss: the guarantee bounds overall accuracy loss against the frontier (degradations minus gains). Individual tasks the frontier solves may be lost.", ""]
                   if loss == "net" else [])),
              f"Across tenant, task type and method, {len(evaluated) - fallbacks} policies had a certified "
              f"threshold and test tasks. {fallbacks} used the forced frontier fallback on test tasks. "
              f"{len(calibrations) - len(evaluated)} had no test tasks.", "",
              *([f"**Warning** — Held-out {loss_label} exceeded epsilon in {exceeded} of {len(evaluated)} "
                 "policy evaluations. See `over_epsilon` in `group-metrics.csv`.", ""] if exceeded else []),
              "Compare each policy's calibration bound with its observed loss in `group-metrics.csv`. "
              "The held-out comparison is descriptive and does not change the selected threshold.", "",
              "See metrics.csv, calibration.json, decisions.csv, and cost-quality.png.", "",
              ("Calibration bounds the event 'frontier succeeded and routed answer failed' per tenant/task type. "
               if loss == "degradation" else
               "Calibration bounds net accuracy loss per tenant/task type: an upper bound on degradation minus a lower bound on gains, each at half the corrected error level. ")
              + "Thresholds are tested in a fixed sequence from cautious to aggressive (stopping at the first failure), with a Bonferroni correction across all methods/groups. This requires independently sampled (IID), representative tasks within each group and independent training/calibration/test splits. Exact duplicate prompts are deduplicated by a label-independent task ID ordering; semantic duplicates and upstream contamination require a separate audit.", "",
              "Threshold curves use test outcomes for reporting only. Do not select a new policy on this test set. Unknown/missing outcomes are excluded, which may bias results; exclusions are recorded. Costs are recorded per completed task and must include all retries in the source data. No model output was generated by this experiment.", "",
              summary["baseline_note"], "", summary["latency_note"], ""]
    if latency_samples:
        report += ["Per-request latency samples and hardware details: routing-latency.json. "
                   "The p50/p99 columns in metrics.csv describe this bounded sample.", ""]
    (output / "report.md").write_text("\n".join(report))
    return _json(summary)


def _plot(output, metrics, synthetic, curve_frame):
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        for (tenant, method), curve in curve_frame.groupby(["tenant", "method"]):
            ax.plot(curve.mean_cost_usd, curve.accuracy, alpha=0.5,
                    label=f"{tenant}/{method} thresholds (test diagnostics)")
        for metric in metrics:
            # Use raw observed task cost and accuracy without manipulating epsilon.
            cost = metric.get("mean_cost_usd", metric.get("mean_cost"))
            accuracy = metric.get("accuracy")
            if cost is not None and accuracy is not None:
                ax.scatter(cost, accuracy)
                ax.annotate(f'{metric["tenant"]}/{metric["method"]}', (cost, accuracy), fontsize=8)
        ax.set(xlabel="Observed mean cost per task (USD)", ylabel="Held-out success rate",
               title="Synthetic pipeline check" if synthetic else "Offline cost-quality comparison")
        if not curve_frame.empty:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output / "cost-quality.png", dpi=140)
    finally:
        plt.close(fig)
