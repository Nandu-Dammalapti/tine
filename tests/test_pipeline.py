import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from tine.data import read_outcomes, synthetic_fixture
from tine.pipeline import complete_tasks, embedding_fingerprint, load_embeddings, preflight, prompt_hash, run_experiment, split_tasks


def test_duplicate_prompts_stay_in_same_partition():
    tasks = pd.DataFrame({"tenant": ["a"] * 20, "task_id": [str(i) for i in range(20)],
                          "prompt": [f"question {i % 10}" for i in range(20)], "task_type": "coding"})
    split = split_tasks(tasks)
    assert set(split.split) == {"train", "score_calibration", "risk_calibration", "test"}
    assert split.groupby("prompt").split.nunique().eq(1).all()
    pd.testing.assert_frame_equal(split, split_tasks(tasks))


@pytest.mark.parametrize("seed", [
    None, True, np.bool_(False), -1, 42.0, [42], np.random.default_rng(0), np.timedelta64(1, "D"),
])
def test_splits_require_a_reproducible_integer_seed(seed):
    tasks = synthetic_fixture(20).drop_duplicates("task_id")
    with pytest.raises(ValueError, match="seed"):
        split_tasks(tasks, seed)


@pytest.mark.parametrize("seed", [None, True, -1, 2**32, np.uint64(2**63)])
def test_preflight_and_run_reject_unsupported_router_seeds(tmp_path, seed):
    from tine.routing import Router

    frame = synthetic_fixture(20)
    with pytest.raises(ValueError, match="seed"):
        preflight(frame, "frontier", seed=seed)
    with pytest.raises(ValueError, match="seed"):
        run_experiment(frame, "frontier", tmp_path / "run", seed=seed)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="seed"):
        Router("frontier", seed=seed)


@pytest.mark.parametrize("seed", [np.int64(0), np.uint32(2**32 - 1)])
def test_preflight_seed_round_trips_through_json_and_matches_run(tmp_path, seed):
    frame = synthetic_fixture(40)
    report = json.loads(json.dumps(preflight(frame, "frontier", seed=seed)))
    assert report["seed"] == int(seed)
    run_experiment(frame, "frontier", tmp_path, seed=seed, thresholds=[0.5])
    assert json.loads((tmp_path / "summary.json").read_text())["seed"] == report["seed"]
    expected = split_tasks(complete_tasks(frame, "frontier")[1], report["seed"])
    actual = pd.read_csv(tmp_path / "splits.csv")
    assert actual.set_index("task_id").split.to_dict() == expected.set_index("task_id").split.to_dict()


@pytest.mark.parametrize("command", ["preflight", "run", "demo"])
def test_invalid_cli_seed_fails_before_reading_data(command, tmp_path, capsys):
    from tine.__main__ import main

    args = [command, "--seed", str(2**32)]
    if command != "demo":
        args += ["--input", str(tmp_path / "missing.jsonl"), "--frontier", "frontier"]
    if command != "preflight":
        args += ["--output", str(tmp_path / "run")]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert "--seed" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_incomplete_outcome_is_excluded_not_filled():
    frame = synthetic_fixture(n_tasks=30)
    missing_id = frame.iloc[0].task_id
    frame = frame.drop(frame.index[0])
    result, tasks, excluded = complete_tasks(frame, "frontier")
    assert missing_id not in tasks.task_id.to_list()
    assert missing_id not in result.task_id.to_list()
    assert len(excluded) == 1


def test_duplicate_tasks_cannot_inflate_calibration_sample_size():
    frame = synthetic_fixture(n_tasks=30)
    copy = frame.loc[frame.task_id == "synthetic-0"].copy()
    copy["task_id"] = "copy-0"
    _, tasks, excluded = complete_tasks(pd.concat([frame, copy], ignore_index=True), "frontier")
    assert len(tasks) == 30
    assert len(excluded) == 1
    assert excluded[0]["reason"] == "duplicate_prompt"


@pytest.mark.parametrize("experiment", ["run", "cascade"])
def test_task_exclusions_reconcile_with_preflight_and_outputs(tmp_path, experiment):
    from tine.cascade import run_cascade_experiment

    clean = synthetic_fixture(60)
    example = clean.loc[clean.task_id == "synthetic-0"]
    # All three copies have the same prompt. Only a fully graded copy is a duplicate.
    missing = example.loc[example.model != "mid"].assign(task_id="a-missing", success=None)
    pending = example.assign(task_id="b-pending", success=None)
    duplicate = example.assign(task_id="z-copy")
    frame = pd.concat([missing, pending, duplicate, clean], ignore_index=True)
    readiness = preflight(frame, "frontier")
    if experiment == "run":
        run, options = run_experiment, {"thresholds": [0.5]}
        summary, decisions = "summary.json", "decisions.csv"
    else:
        run, options = run_cascade_experiment, {"seeds": [0], "catches": [1.0], "epsilons": [0.02]}
        summary, decisions = "cascade-summary.json", "cascade-runs.csv"
    result = run(frame, "frontier", tmp_path, **options)
    for report in (readiness, result, json.loads((tmp_path / summary).read_text())):
        assert report["input_tasks"] == 63
        assert report["complete_tasks"] == 60
        assert report["excluded_tasks"] == 3
        assert report["excluded_by_reason"] == {"missing_models": 1, "pending_only": 1, "duplicate_prompt": 1}
    details = json.loads((tmp_path / "excluded.json").read_text())
    assert details == readiness["excluded"]
    assert all("prompt" not in item for item in details)
    by_id = {item["task_id"]: item for item in details}
    assert by_id["a-missing"]["reason"] == "missing_models"
    assert by_id["a-missing"]["missing_models"] == ["mid"]
    assert by_id["a-missing"]["pending_outcomes"] == 2
    assert by_id["b-pending"]["reason"] == "pending_only"
    assert by_id["z-copy"]["reason"] == "duplicate_prompt"
    assert by_id["z-copy"]["retained_task_id"] == "synthetic-0"
    text = (tmp_path / "report.md").read_text()
    assert "Retained 60 of 63" in text and "1 duplicate" in text and "excluded.json" in text

    # Reusing the output directory must clear the previous exclusion records.
    before = (tmp_path / decisions).read_bytes()
    run(clean, "frontier", tmp_path, **options)
    assert (tmp_path / decisions).read_bytes() == before
    assert json.loads((tmp_path / "excluded.json").read_text()) == []
    updated = json.loads((tmp_path / summary).read_text())
    assert updated["excluded_by_reason"] == dict.fromkeys(result["excluded_by_reason"], 0)
    assert "Retained 60 of 60" in (tmp_path / "report.md").read_text()


def test_duplicate_references_stay_within_each_tenant():
    frame = synthetic_fixture(10)
    other = frame.assign(tenant="other", task_id="other-" + frame.task_id)
    copies = pd.concat([frame.iloc[:3], other.iloc[:3]]).assign(task_id="z-copy")
    mixed = pd.concat([copies, other, frame], ignore_index=True).sample(frac=1, random_state=7)
    _, tasks, excluded = complete_tasks(mixed, "frontier")
    assert len(tasks) == 20
    assert {row["tenant"]: row["retained_task_id"] for row in excluded} == {
        "synthetic": "synthetic-0", "other": "other-synthetic-0",
    }


@pytest.mark.parametrize("separator", ["\n", "\r\n", "\r"])
def test_csv_import_keeps_distinct_multiline_prompts_for_evaluation(tmp_path, separator):
    # The record separators are independent of the line endings inside quotes.
    path = tmp_path / "outcomes.csv"
    records = ["tenant,task_id,prompt,task_type,model,success,cost_usd",
               'a,one,"first\nsecond",coding,frontier,1,0.1',
               'a,two,"first\r\nsecond",coding,frontier,0,0.2']
    path.write_bytes((separator.join(records) + separator).encode("utf-8-sig"))
    _, tasks, excluded = complete_tasks(read_outcomes(path), "frontier")
    assert excluded == []
    assert dict(zip(tasks.task_id, tasks.prompt, strict=True)) == {"one": "first\nsecond", "two": "first\r\nsecond"}


def test_embeddings_are_bound_to_prompts_and_no_pickle(tmp_path):
    tasks = pd.DataFrame([{"tenant": "a", "task_id": "x", "prompt": "hello"}])
    path = tmp_path / "features.npz"
    np.savez(path, tenants=["a"], task_ids=["x"], prompt_hashes=[prompt_hash("hello")], embeddings=[[1.0, 2.0]])
    lookup = load_embeddings(path, tasks)
    assert np.allclose(lookup[("a", "x")], [1, 2])
    tasks.loc[0, "prompt"] = "changed"
    with pytest.raises(ValueError, match="stale"):
        load_embeddings(path, tasks)


@pytest.mark.parametrize("vectors", [[[1+2j, 3+4j]], [["one", "two"]], [[True, False]]])
def test_embeddings_require_real_numeric_vectors(tmp_path, vectors):
    tasks = pd.DataFrame([{"tenant": "a", "task_id": "x", "prompt": "hello"}])
    path = tmp_path / "features.npz"
    np.savez(path, tenants=["a"], task_ids=["x"], prompt_hashes=[prompt_hash("hello")], embeddings=vectors)
    with pytest.raises(ValueError, match="real numeric"):
        load_embeddings(path, tasks)


@pytest.mark.parametrize("name", ["tenants", "task_ids", "prompt_hashes", "embeddings"])
def test_embedding_archive_requires_each_array_exactly_once(tmp_path, name):
    tasks = pd.DataFrame([{"tenant": "a", "task_id": "x", "prompt": "hello"}])
    path = tmp_path / "features.npz"
    fields = dict(tenants=["a"], task_ids=["x"], prompt_hashes=[prompt_hash("hello")],
                  embeddings=[[1.0, 2.0]])
    value = fields.pop(name)
    np.savez_compressed(path, **fields)
    with pytest.raises(ValueError, match=name):
        load_embeddings(path, tasks)

    data = BytesIO()
    np.save(data, value)
    with ZipFile(path, "a") as archive:
        archive.writestr(name + ".npy", data.getvalue())
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr(name + ".npy", data.getvalue())
    with pytest.raises(ValueError, match=name):
        load_embeddings(path, tasks)


def test_embedding_archive_rejects_conflicting_alias_and_non_array_members(tmp_path):
    tasks = pd.DataFrame([{"tenant": "a", "task_id": "x", "prompt": "hello"}])
    path = tmp_path / "features.npz"
    metadata = dict(tenants=["a"], task_ids=["x"], prompt_hashes=[prompt_hash("hello")])
    np.savez_compressed(path, **metadata, embeddings=[[1, 2]], version=[1])
    assert load_embeddings(path, tasks)[("a", "x")].tolist() == [1, 2]
    other = BytesIO()
    np.save(other, [[8, 9]])
    with ZipFile(path, "a") as archive:
        archive.writestr("embeddings", other.getvalue())
    with pytest.raises(ValueError, match="embeddings"):
        load_embeddings(path, tasks)

    np.savez(path, **metadata)
    with ZipFile(path, "a") as archive:
        archive.writestr("embeddings.npy", b"not an array")
    with pytest.raises(ValueError, match="embeddings"):
        load_embeddings(path, tasks)


def test_embedding_archive_rejects_standalone_array(tmp_path):
    path = tmp_path / "features.npy"
    np.save(path, [[1, 2]])
    with pytest.raises(ValueError, match="NPZ"):
        load_embeddings(path, pd.DataFrame([{"tenant": "a", "task_id": "x", "prompt": "hello"}]))


def test_embedding_metadata_shape_is_checked_before_lookup(tmp_path):
    tasks = pd.DataFrame([{"tenant": "a", "task_id": "x", "prompt": "hello"}])
    path = tmp_path / "features.npz"
    np.savez(path, tenants=[["a"]], task_ids=["x"], prompt_hashes=[prompt_hash("hello")], embeddings=[[1, 2]])
    with pytest.raises(ValueError, match="one-dimensional"):
        load_embeddings(path, tasks)


def test_loading_embeddings_retains_only_requested_tasks(tmp_path):
    tasks = pd.DataFrame([{"tenant": "a", "task_id": "x", "prompt": "hello"}])
    path = tmp_path / "features.npz"
    np.savez(path, tenants=["a", "a", "other"], task_ids=["x", "unused", "x"],
             prompt_hashes=[prompt_hash("hello"), prompt_hash("unused"), prompt_hash("private")],
             embeddings=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert set(load_embeddings(path, tasks)) == {("a", "x")}


def test_embedding_fingerprint_tracks_values_and_identity_not_archive_order():
    tasks = pd.DataFrame([
        {"tenant": "a", "task_id": "x", "prompt": "hello"},
        {"tenant": "a", "task_id": "y", "prompt": "world"},
    ])
    lookup = {("a", "x"): np.array([1.0, 2.0]), ("a", "y"): np.array([3.0, 4.0])}
    original = embedding_fingerprint(lookup, tasks)
    reordered = {key: value.astype(">f8") for key, value in reversed(list(lookup.items()))}
    reordered[("unused", "task")] = np.array([50.0, 60.0])
    assert embedding_fingerprint(reordered, tasks.iloc[::-1]) == original
    lookup[("a", "x")][0] += 0.25
    assert embedding_fingerprint(lookup, tasks) != original
    lookup[("a", "x")][0] -= 0.25
    tasks.loc[0, "prompt"] = "different prompt"
    assert embedding_fingerprint(lookup, tasks) != original


def test_full_experiment_reports_fallback_and_no_split_leakage(tmp_path):
    frame = synthetic_fixture(n_tasks=60, seed=12)
    result = run_experiment(frame, "frontier", tmp_path, synthetic=True)
    assert result["synthetic"] is True
    assert result["complete_tasks"] == 60
    assert {item["method"] for item in result["metrics"]} == {"frontier", "random", "oracle", "logistic", "knn", "cluster"}
    calibration = json.loads((tmp_path / "calibration.json").read_text())
    assert all(item["force_frontier"] for item in calibration)
    routed = [row for row in result["group_metrics"] if row["method"] in {"logistic", "knn", "cluster"}]
    assert len(routed) == 3
    assert all(row["force_frontier"] and row["calibration_upper_bound"] is None for row in routed)
    assert all(row["held_out_loss"] == 0 and not row["over_epsilon"] for row in routed)
    readiness = preflight(frame, "frontier")
    # One group x three methods; thresholds use fixed-sequence testing, not Bonferroni.
    assert readiness["comparisons"] == len(calibration) == 3
    assert readiness["minimum_risk_tasks_at_zero_degradations"] == 203
    assert readiness["groups"][0]["risk_calibration"] == calibration[0]["n"]
    assert readiness["groups"][0]["enough_risk_tasks_at_zero_degradations"] is False
    choices = pd.read_csv(tmp_path / "decisions.csv")
    assert choices.loc[choices.method.isin(["logistic", "knn", "cluster"]), "model"].eq("frontier").all()
    splits = pd.read_csv(tmp_path / "splits.csv")
    assert splits.groupby("prompt_hash").split.nunique().eq(1).all()
    assert (tmp_path / "cost-quality.png").read_bytes().startswith(b"\x89PNG")
    assert "SYNTHETIC" in (tmp_path / "report.md").read_text()



def test_reordering_outcomes_preserves_calibration_and_routing(tmp_path):
    frame = synthetic_fixture(n_tasks=200, seed=12)
    shuffled = frame.sample(frac=1, random_state=7).reset_index(drop=True)
    # Use a permissive synthetic limit so the test exercises routes beyond fallback.
    first = run_experiment(frame, "frontier", tmp_path / "first", epsilon=0.4)
    second = run_experiment(shuffled, "frontier", tmp_path / "second", epsilon=0.4)
    assert first["dataset_sha256"] == second["dataset_sha256"]
    for filename in ("splits.csv", "calibration.json", "curves.csv", "decisions.csv", "group-metrics.csv"):
        assert (tmp_path / "first" / filename).read_bytes() == (tmp_path / "second" / filename).read_bytes()


def test_dataset_fingerprint_distinguishes_small_costs(tmp_path):
    frame = synthetic_fixture(n_tasks=16)
    frame.loc[0, "cost_usd"] = 1e-11
    first = run_experiment(frame, "frontier", tmp_path / "first", thresholds=[0.5])
    frame.loc[0, "cost_usd"] = 2e-11
    second = run_experiment(frame, "frontier", tmp_path / "second", thresholds=[0.5])
    assert first["dataset_sha256"] != second["dataset_sha256"]


@pytest.mark.parametrize("loss,expected,exceeds", [("net", 6 / 150, False), ("degradation", 7 / 150, True)])
def test_held_out_warning_uses_configured_loss_after_calibration(tmp_path, loss, expected, exceeds):
    frame = synthetic_fixture(n_tasks=1000)
    split = split_tasks(frame.drop_duplicates("task_id").reset_index(drop=True))
    test_ids = split.loc[split.split == "test", "task_id"].tolist()
    # This task type has a policy for each method but no held-out observations.
    train_id = split.loc[split.split == "train", "task_id"].iloc[0]
    frame.loc[frame.task_id == train_id, "task_type"] = "train-only"
    # At threshold zero the cheapest model always wins. It has no calibration
    # losses, then loses seven frontier successes and gains one on the test set.
    frame.loc[frame.task_id.isin(split.loc[split.split.isin(["risk_calibration", "test"]), "task_id"]),
              "success"] = True
    frame.loc[frame.task_id.isin(test_ids[:7]) & (frame.model == "cheap"), "success"] = False
    frame.loc[(frame.task_id == test_ids[7]) & (frame.model == "frontier"), "success"] = False
    run_experiment(frame, "frontier", tmp_path, thresholds=[0.0], epsilon=0.04, loss=loss)

    summary = json.loads((tmp_path / "summary.json").read_text())
    calibration = json.loads((tmp_path / "calibration.json").read_text())
    bounds = {row["method"]: row["upper_bound"] for row in calibration if row["task_type"] == "coding"}
    for row in summary["group_metrics"]:
        assert row["task_type"] == "coding"
        if row["method"] not in bounds:
            assert "over_epsilon" not in row
            continue
        assert not row["force_frontier"]
        assert row["calibration_upper_bound"] == bounds[row["method"]] <= 0.04
        assert row["degradations"] == 7 and row["gains"] == 1
        assert row["held_out_loss"] == expected
        assert row["over_epsilon"] is exceeds
    groups = pd.read_csv(tmp_path / "group-metrics.csv").set_index("method")
    assert groups.loc["knn", "held_out_loss"] == pytest.approx(expected)
    assert pd.isna(groups.loc["random", "over_epsilon"])
    report = (tmp_path / "report.md").read_text()
    assert ("**Warning**" in report) is exceeds
    assert "3 had no test tasks" in report
    if exceeds:
        assert "degradation rate exceeded epsilon in 3 of 3" in report
    assert "group-metrics.csv" in report


def test_empty_threshold_grid_writes_frontier_fallback_report(tmp_path):
    frame = synthetic_fixture(n_tasks=60, seed=12)
    run_experiment(frame, "frontier", tmp_path, thresholds=[], synthetic=True)

    calibration = json.loads((tmp_path / "calibration.json").read_text())
    assert all(item["force_frontier"] and item["thresholds_tested"] == 0 for item in calibration)
    choices = pd.read_csv(tmp_path / "decisions.csv")
    assert choices.loc[choices.method.isin(["logistic", "knn", "cluster"]), "model"].eq("frontier").all()
    curves = pd.read_csv(tmp_path / "curves.csv")
    assert curves.empty
    assert {"tenant", "method", "tau", "mean_cost_usd", "accuracy"} <= set(curves.columns)
    assert (tmp_path / "cost-quality.png").is_file()


@pytest.mark.parametrize("index_kind", ["overlap", "repeated", "named"])
def test_task_splits_match_independent_tenants_with_reused_row_labels(index_kind):
    frames = [
        pd.DataFrame({"tenant": tenant, "task_id": [str(i) for i in range(16)],
                      "prompt": [f"{tenant} question {i % 12}" for i in range(16)]})
        for tenant in ("a", "b")
    ]
    combined = pd.concat(frames)
    expected = pd.concat([split_tasks(frame) for frame in frames])
    if index_kind == "repeated":
        combined.index = [1] * len(combined)
    elif index_kind == "named":
        combined.index = combined.index.rename("tenant")
    expected.index = combined.index
    before = combined.copy()
    pd.testing.assert_frame_equal(split_tasks(combined), expected)
    pd.testing.assert_frame_equal(combined, before)


def test_task_splits_ignore_unused_tenant_categories():
    tasks = pd.DataFrame({"tenant": pd.Categorical(["team"] * 12, categories=["team", "unused"]),
                          "prompt": [f"case {i}" for i in range(12)]})
    assert set(split_tasks(tasks).split) == {"train", "score_calibration", "risk_calibration", "test"}


@pytest.mark.parametrize("missing", [None, "   "])
def test_task_splits_reject_missing_tenant_instead_of_leaving_unassigned_rows(missing):
    tasks = pd.DataFrame({"tenant": ["team"] * 12 + [missing] * 12, "prompt": [f"case {i}" for i in range(24)]})
    with pytest.raises(ValueError, match="tenant"):
        split_tasks(tasks)


def test_insufficient_unique_prompts_refused():
    tasks = pd.DataFrame({"tenant": "x", "task_id": [str(i) for i in range(7)], "prompt": [str(i) for i in range(7)]})
    with pytest.raises(ValueError, match="at least 8"):
        split_tasks(tasks)


def test_source_split_provenance_does_not_override_experiment_partitions(tmp_path):
    frame = synthetic_fixture(n_tasks=30)
    frame["split"] = "upstream-test"
    frame["split_source"] = "upstream-release"
    original = frame.copy(deep=True)
    result = run_experiment(frame, "frontier", tmp_path, thresholds=[0.5])
    pd.testing.assert_frame_equal(frame, original)
    partitions = pd.read_csv(tmp_path / "splits.csv")
    assert set(partitions.split) == {"train", "score_calibration", "risk_calibration", "test"}
    assert result["complete_tasks"] == 30


def test_failed_demo_rerun_preserves_report_and_source_snapshot(tmp_path, monkeypatch):
    from tine.__main__ import main

    output = tmp_path / "demo"
    main(["demo", "--tasks", "20", "--output", str(output)])
    previous = {path.name: path.read_bytes() for path in output.iterdir()}

    def fail_plot(*args):
        raise OSError("plot failed")

    monkeypatch.setattr("tine.pipeline._plot", fail_plot)
    with pytest.raises(OSError, match="plot failed"):
        main(["demo", "--tasks", "25", "--output", str(output)])
    assert {path.name: path.read_bytes() for path in output.iterdir()} == previous


def test_failed_chart_write_closes_figure_and_leaves_no_new_run(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    figures = plt.get_fignums()

    def fail_save(*args, **kwargs):
        raise OSError("chart storage failure")

    monkeypatch.setattr(Figure, "savefig", fail_save)
    with pytest.raises(OSError, match="chart storage failure"):
        run_experiment(synthetic_fixture(20), "frontier", tmp_path / "run", thresholds=[0.5])
    assert plt.get_fignums() == figures
    assert not (tmp_path / "run").exists()


def test_run_cli_recognizes_synthetic_provenance_in_mixed_data(tmp_path):
    from tine.__main__ import main
    from tine.data import write_outcomes

    frame = synthetic_fixture(20)
    frame["cost_source"] = "recorded"
    frame["success_label_source"] = "graded"
    frame.loc[0, "cost_source"] = "synthetic"
    source = tmp_path / "mixed.jsonl"
    write_outcomes(frame, source)
    output = tmp_path / "run"
    main(["run", "--input", str(source), "--frontier", "frontier", "--output", str(output)])
    assert json.loads((output / "summary.json").read_text())["synthetic"] is True
    assert "SYNTHETIC" in (output / "report.md").read_text()
    assert not (output / "synthetic-outcomes.jsonl").exists()


@pytest.mark.parametrize("fixed_embeddings", [False, True])
@pytest.mark.parametrize("rule,loss", [("absolute", "degradation"), ("relative", "net")])
def test_latency_cli_reports_each_tenant_and_matches_frozen_batch_decisions(tmp_path, fixed_embeddings, rule, loss):
    from tine.__main__ import main
    from tine.data import write_outcomes

    first = synthetic_fixture(40)
    second = first.copy()
    second["tenant"] = "second-team"
    source = tmp_path / "outcomes.jsonl"
    write_outcomes(pd.concat([first, second]), source)
    output = tmp_path / "report"
    command = ["run", "--input", str(source), "--frontier", "frontier", "--output", str(output)]
    command += ["--rule", rule, "--loss", loss]
    command += ["--epsilon", "0.04" if loss == "net" else "0.02"]
    if fixed_embeddings:
        tasks = pd.concat([first, second]).drop_duplicates(["tenant", "task_id"])
        vectors = tmp_path / "embeddings.npz"
        np.savez(vectors, tenants=tasks.tenant.to_numpy(dtype=str), task_ids=tasks.task_id.to_numpy(dtype=str),
                 prompt_hashes=tasks.prompt.map(prompt_hash).to_numpy(dtype=str),
                 embeddings=np.random.default_rng(17).normal(size=(len(tasks), 8)))
        command += ["--embeddings", str(vectors)]
    main([*command, "--latency-samples", "3"])
    summary = json.loads((output / "summary.json").read_text())
    if fixed_embeddings:
        assert len(summary["embedding_sha256"]) == 64
        assert summary["embedding_fingerprint_format"] == "tine-embedding-features-v1"
    else:
        assert summary["embedding_sha256"] is None
    report = json.loads((output / "routing-latency.json").read_text())
    assert report["synthetic"] is True
    assert report["rule"] == rule and report["loss"] == loss
    assert report["environment"]["machine"]
    assert "network" in report["scope"]
    assert len(report["results"]) == 6
    decisions = pd.read_csv(output / "decisions.csv").set_index(["tenant", "method", "task_id"])
    metrics = pd.read_csv(output / "metrics.csv").set_index(["tenant", "method"])
    for result in report["results"]:
        assert result["rule"] == rule
        key = (result["tenant"], result["method"])
        assert result["samples"] == metrics.loc[key, "routing_latency_samples"] == 3
        assert 0 <= result["p50_ms"] <= result["p99_ms"] <= result["max_ms"]
        for observation in result["observations"]:
            assert decisions.loc[(*key, observation["task_id"]), "model"] == observation["selected_model"]
            assert "prompt" not in observation
    # Disabling the optional benchmark must remove old measurements on rerun.
    main(command)
    assert not (output / "routing-latency.json").exists()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["latency_samples_requested"] == 0
    assert all(item["routing_p99_ms"] is None for item in summary["metrics"])


@pytest.mark.parametrize("samples", [-1, True, 1.5])
def test_invalid_latency_count_cannot_replace_existing_output(tmp_path, samples):
    output = tmp_path / "run"
    output.mkdir()
    (output / "report.md").write_text("previous results")
    with pytest.raises(ValueError, match="latency_samples"):
        run_experiment(synthetic_fixture(20), "frontier", output, latency_samples=samples)
    assert (output / "report.md").read_text() == "previous results"


def test_preflight_cli_uses_the_selected_loss_for_group_readiness(tmp_path, capsys):
    from tine.__main__ import main
    from tine.data import write_outcomes

    source = tmp_path / "outcomes.jsonl"
    write_outcomes(synthetic_fixture(100), source)
    args = ["preflight", "--input", str(source), "--frontier", "frontier", "--epsilon", "0.2"]
    main(args)
    default = json.loads(capsys.readouterr().out)
    main([*args, "--loss", "net"])
    net = json.loads(capsys.readouterr().out)
    assert default["loss"] == "degradation" and net["loss"] == "net"
    assert default["comparisons"] == net["comparisons"] == 3
    assert default["groups"][0]["risk_calibration"] == net["groups"][0]["risk_calibration"] == 20
    assert default["minimum_risk_tasks_at_zero_degradations"] == 19
    assert default["groups"][0]["enough_risk_tasks_at_zero_degradations"] is True
    assert net["minimum_risk_tasks_at_zero_degradations"] == 22
    assert net["groups"][0]["enough_risk_tasks_at_zero_degradations"] is False
    assert "zero gains" in net["risk_task_assumption"]


def test_relative_rule_and_net_loss_are_recorded_and_validated(tmp_path):
    frame = synthetic_fixture(n_tasks=400, seed=3)
    summary = run_experiment(frame, "frontier", tmp_path / "run", rule="relative", loss="net")
    assert summary["rule"] == "relative" and summary["loss"] == "net"
    calibration = json.loads((tmp_path / "run" / "calibration.json").read_text())
    assert all(item["loss"].startswith("net_accuracy_loss") and "gains" in item for item in calibration)
    assert all("difference of one-sided Clopper-Pearson bounds" in item["bound"] for item in calibration)
    report = (tmp_path / "run" / "report.md").read_text()
    assert "Rule: relative. Loss: net." in report and "Relative rule" in report and "Net loss" in report
    assert "Calibration bounds net accuracy loss" in report
    assert "Calibration bounds the event" not in report
    assert "each at half the corrected error level" in report
    default = run_experiment(frame, "frontier", tmp_path / "default")
    assert default["rule"] == "absolute" and default["loss"] == "degradation"
    assert "Calibration bounds the event" in (tmp_path / "default/report.md").read_text()
    for bad in [{"rule": "best"}, {"loss": "gross"}]:
        with pytest.raises(ValueError):
            run_experiment(frame, "frontier", tmp_path / "bad", **bad)
