import numpy as np
import pandas as pd
import pytest

from tine.__main__ import main
from tine.cascade import (candidate_chains, certify_chain, chain_metrics, run_cascade_experiment,
                          select_chain, simulated_passes)
from tine.data import synthetic_fixture

# Columns: 0 cheap, 1 mid, 2 frontier.
OUTCOMES = np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]], dtype=bool)
COSTS = np.tile([1.0, 2.0, 10.0], (4, 1))


@pytest.mark.parametrize("field", ["passes", "eligible"])
def test_masked_check_or_gate_cannot_decide_escalation(field):
    flags = np.ma.array(np.ones_like(OUTCOMES), mask=False)
    flags[1, 0] = np.ma.masked
    with pytest.raises(ValueError, match=f"{field}.*masked"):
        chain_metrics([0], OUTCOMES, COSTS, 2, **{field: flags})


def test_simulated_passes_reject_masked_labels():
    labels = np.ma.array(OUTCOMES, mask=False, copy=True)
    labels[0, 0] = np.ma.masked
    with pytest.raises(ValueError, match="outcomes.*masked"):
        simulated_passes(labels, 0.9, np.random.default_rng(42))


def test_perfect_check_never_degrades_and_counts_every_attempt():
    m = chain_metrics([0, 1], OUTCOMES, COSTS, 2, catch=1.0)
    # task0: 1; task1: 1+2; task2: 1+2+10; task3: 1+2+10 -> 30 vs frontier 40
    assert m["savings"] == pytest.approx(0.25)
    assert m["degradation_rate"] == 0
    assert m["accuracy"] == 0.75 == m["frontier_accuracy"]
    assert m["frontier_call_rate"] == 0.5
    assert m["mean_calls"] == pytest.approx((1 + 2 + 3 + 3) / 4)


def test_missed_failures_ship_and_degrade():
    m = chain_metrics([0], OUTCOMES, COSTS, 2, catch=0.0)
    assert m["frontier_call_rate"] == 0
    assert m["accuracy"] == 0.25
    assert m["degradation_rate"] == 0.5  # tasks 1 and 2: frontier right, cheap wrong
    half = chain_metrics([0], OUTCOMES, COSTS, 2, catch=0.5)
    assert half["degradation_rate"] == pytest.approx(0.25)


def test_chain_validation():
    with pytest.raises(ValueError):
        chain_metrics([2], OUTCOMES, COSTS, 2)
    with pytest.raises(ValueError):
        chain_metrics([0, 0], OUTCOMES, COSTS, 2)
    with pytest.raises(ValueError):
        chain_metrics([0], OUTCOMES, COSTS, 2, catch=1.5)


@pytest.mark.parametrize("changes", [
    {"chain": [-1]}, {"chain": [True]}, {"frontier_index": True},
    {"outcomes": OUTCOMES.astype(float)}, {"costs": COSTS.astype(complex) + 2j},
    {"passes": np.full(OUTCOMES.shape, None)}, {"passes": OUTCOMES.astype(float)},
])
def test_cascade_rejects_ambiguous_measurements_and_indices(changes):
    arguments = {"chain": [0], "outcomes": OUTCOMES, "costs": COSTS, "frontier_index": 2}
    with pytest.raises(ValueError):
        chain_metrics(**(arguments | changes))


def test_candidates_exclude_frontier_and_pricier_models():
    costs = np.tile([1.0, 20.0, 10.0], (4, 1))
    assert candidate_chains(OUTCOMES, costs, 2) == [[0]]
    assert [0, 1] in candidate_chains(OUTCOMES, COSTS, 2)


def test_select_respects_epsilon_and_falls_back():
    assert select_chain(OUTCOMES, COSTS, 2, catch=1.0, epsilon=0.0) != []
    assert select_chain(OUTCOMES, COSTS, 2, catch=0.0, epsilon=0.0) == []


def test_cascade_rejects_a_pending_second_tenant_without_replacing_results(tmp_path):
    frame = synthetic_fixture(n_tasks=60)
    pending = frame.loc[frame.task_id == frame.task_id.iloc[0]].assign(tenant="other", success=None)
    mixed = pd.concat([frame, pending], ignore_index=True)
    report = tmp_path / "report.md"
    report.write_text("previous report")
    with pytest.raises(ValueError, match="one tenant"):
        run_cascade_experiment(mixed, "frontier", tmp_path, seeds=[0], epsilons=[0.02], catches=[1.0])
    assert report.read_text() == "previous report"


def test_experiment_writes_held_out_summary(tmp_path):
    frame = synthetic_fixture(n_tasks=200, seed=5)
    result = run_cascade_experiment(frame, "frontier", tmp_path, seeds=range(3),
                                    epsilons=(0.02,), catches=(1.0, 0.9))
    summary = pd.read_csv(tmp_path / "cascade-summary.csv")
    assert len(summary) == 4 and result["complete_tasks"] == 200  # 2 catches x 2 methods
    assert set(summary.method) == {"uncertified", "certified"}
    runs = pd.read_csv(tmp_path / "cascade-runs.csv")
    assert len(runs) == 12 and runs.chain.str.endswith("frontier").all()
    assert (runs.loc[runs["catch"] == 1.0, "degradation_rate"] == 0).all()
    certified = runs[(runs.method == "certified") & (runs.chain != "frontier")]
    assert (certified.certified_bound <= 0.02).all()
    assert "hidden tests" in (tmp_path / "report.md").read_text()
    assert result["synthetic"] is True
    assert "SYNTHETIC outcomes" in (tmp_path / "report.md").read_text()


@pytest.mark.parametrize(("kwargs", "field"), [
    ({"seeds": [4, 7, np.int64(4)]}, "seed"),
    ({"epsilons": [0.02, 0.01, 2e-2]}, "epsilon"),
    ({"catches": [1, 0.9, 1.0]}, "catch"),
])
def test_duplicate_sweep_values_preserve_previous_results(tmp_path, kwargs, field):
    summary = tmp_path / "cascade-summary.json"
    summary.write_text("{}")
    settings = {"seeds": [0, 1], "epsilons": [0.02], "catches": [1.0], **kwargs}
    with pytest.raises(ValueError, match=field):
        run_cascade_experiment(synthetic_fixture(200), "frontier", tmp_path, **settings)
    assert summary.read_text() == "{}"
    assert list(tmp_path.iterdir()) == [summary]


def test_sweep_has_one_run_per_seed_setting_and_method(tmp_path):
    import json

    run_cascade_experiment(synthetic_fixture(200), "frontier", tmp_path,
                           seeds=iter([np.int64(7), 2]), epsilons=[0.02, 0.01], catches=[1.0, 0.9])
    result = json.loads((tmp_path / "cascade-summary.json").read_text())
    assert result["seed_values"] == [7, 2]
    assert result["seeds"] == 2
    runs = pd.read_csv(tmp_path / "cascade-runs.csv")
    assert len(runs) == 16
    assert not runs.duplicated(["seed", "catch", "epsilon", "method"]).any()
    assert all(row["frontier_only_runs"] <= 2 for row in result["summary"])


def test_failed_cascade_rerun_preserves_previous_report(tmp_path, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    previous = {"report.md": "Previous report", "cascade-runs.csv": "Previous runs",
                "cascade-summary.csv": "Previous summary", "notes.txt": "User notes"}
    for name, content in previous.items():
        (output / name).write_text(content)
    to_csv = pd.DataFrame.to_csv

    def fail_summary(frame, path, **kwargs):
        if path.name == "cascade-summary.csv":
            raise OSError("Disk write failed")
        return to_csv(frame, path, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_summary)
    with pytest.raises(OSError, match="Disk write failed"):
        run_cascade_experiment(synthetic_fixture(100), "frontier", output,
                               seeds=[42], catches=[1], epsilons=[0.02])
    assert {path.name: path.read_text() for path in output.iterdir()} == previous


def test_cli(tmp_path, capsys):
    from tine.data import write_outcomes
    write_outcomes(synthetic_fixture(n_tasks=120, seed=6), tmp_path / "o.jsonl")
    main(["cascade", "--input", str(tmp_path / "o.jsonl"), "--frontier", "frontier",
          "--output", str(tmp_path / "out"), "--seeds", "2", "--epsilon", "0.02", "--catch", "1.0"])
    assert "Report:" in capsys.readouterr().out


@pytest.mark.parametrize("option", [
    ["--epsilon", "0.02", "2e-2"],
    ["--catch", "1", "1.0"],
    ["--seeds", "0"],
])
def test_cli_rejects_invalid_sweep_before_reading_outcomes(tmp_path, capsys, option):
    with pytest.raises(SystemExit) as error:
        main(["cascade", "--input", str(tmp_path / "missing.jsonl"), "--frontier", "frontier",
              "--output", str(tmp_path / "out"), *option])
    assert error.value.code == 2
    assert option[0] in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_observed_checks_drive_escalation():
    # cheap model's wrong answer on task 1 passes the check -> ships wrong.
    passes = OUTCOMES.copy()
    passes[1, 0] = True
    m = chain_metrics([0], OUTCOMES, COSTS, 2, passes=passes)
    assert m["degradation_rate"] == 0.25
    assert m["accuracy"] == 0.5  # task0 right; task1 shipped wrong; task2 escalated right; task3 none
    assert m["frontier_call_rate"] == 0.5


def test_simulated_passes_never_reject_right_answers():
    rng = np.random.default_rng(0)
    passes = simulated_passes(np.ones((50, 2), dtype=bool), 0.9, rng)
    assert passes.all()
    wrong = simulated_passes(np.zeros((5000, 1), dtype=bool), 0.9, rng)
    assert 0.07 < wrong.mean() < 0.13


@pytest.mark.parametrize("entrypoint", ["plain", "gated", "variants"])
@pytest.mark.parametrize("missing_part", ["choose", "certify", "both"])
def test_certification_requires_explicit_check_results(entrypoint, missing_part):
    from tine.cascade import certify_chain, certify_gated_chain, certify_policies

    outcomes = np.ones((400, 2), dtype=bool)
    outcomes[:200, 0] = False
    costs = np.tile([1.0, 10.0], (400, 1))
    # Explicitly unchecked answers lose half the tasks. A missing matrix must
    # never switch to the simulator's perfect catch assumption and certify them.
    choose = (outcomes, costs, np.ones_like(outcomes), None)
    certify = (outcomes.copy(), costs.copy(), np.ones_like(outcomes), None)
    if missing_part in ("choose", "both"):
        choose = (*choose[:2], None, None)
    if missing_part in ("certify", "both"):
        certify = (*certify[:2], None, None)
    with pytest.raises(ValueError, match="explicit check results"):
        if entrypoint == "plain":
            certify_chain([[0]], choose[:3], certify[:3], 1, epsilon=0.04, delta=0.05)
        elif entrypoint == "gated":
            certify_gated_chain([[0]], [None], choose, certify, 1, epsilon=0.04, delta=0.05)
        else:
            certify_policies([[0]], [("fixture", choose, certify)], 1, epsilon=0.04, delta=0.05)


def test_selection_returns_a_reusable_chain_from_one_shot_indices():
    selected = select_chain(OUTCOMES, COSTS, 2, epsilon=0.0, chains=[iter([0, 1])])
    assert selected == [0, 1]
    assert chain_metrics(selected, OUTCOMES, COSTS, 2)["savings"] == pytest.approx(0.25)


def test_candidate_generator_can_reuse_its_list_between_yields():
    def candidates():
        chain = [0]
        yield chain
        chain[0] = 1
        yield chain

    outcomes = np.ones((400, 3), dtype=bool)
    costs = np.tile([1.0, 2.0, 10.0], (400, 1))
    choose = (outcomes, costs, outcomes)
    certify = (outcomes.copy(), costs.copy(), outcomes.copy())
    assert select_chain(outcomes, costs, 2, epsilon=0.02, chains=candidates()) == [0]
    chain, bound = certify_chain(candidates(), choose, certify, 2, epsilon=0.02, delta=0.05)
    assert chain == [0] and bound <= 0.02


@pytest.mark.parametrize("candidate", [list, iter])
def test_certification_falls_back_when_certify_part_disagrees(candidate):
    n = 400
    good = np.ones((n, 3), dtype=bool)
    costs = np.tile([1.0, 2.0, 10.0], (n, 1))
    bad = good.copy()
    bad[: n // 10, 0] = False  # cheap model wrong on 10% of the certify part
    passes_bad = bad.copy()
    passes_bad[:, 0] = True    # and the check misses it
    choose = (good, costs, good)
    chain, bound = certify_chain([candidate([0])], choose, (bad, costs, passes_bad), 2, epsilon=0.02, delta=0.05)
    assert chain == [] and bound is None
    chain, bound = certify_chain([candidate([0])], choose, choose, 2, epsilon=0.02, delta=0.05)
    assert chain == [0] and bound <= 0.02


def test_measured_checks_input(tmp_path):
    frame = synthetic_fixture(n_tasks=150, seed=7)
    checks = frame[["task_id", "model"]].assign(passed=frame.success.astype(bool))
    result = run_cascade_experiment(frame, "frontier", tmp_path, checks=checks, seeds=range(2),
                                    epsilons=(0.02,), catches=(1, 1))  # measured checks replace simulated catches
    assert {row["catch"] for row in result["summary"]} == {"measured"}
    assert result["check_mode"] == "measured"
    assert result["check_coverage"]["known_checks"] == len(frame)
    assert result["check_coverage"]["unknown_checks"] == 0
    assert "check execution costs are excluded" in result["cost_scope"]


@pytest.mark.parametrize("kwargs", [
    {"catches": [1.5]}, {"epsilons": [float("nan")]}, {"delta": 0},
    {"fractions": [0.5, 0.5]}, {"seeds": []}, {"epsilons": []},
    {"seeds": [True]}, {"max_length": 0},
])
def test_invalid_experiment_settings_fail_before_creating_output(tmp_path, kwargs):
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        run_cascade_experiment(synthetic_fixture(20), "frontier", output, **kwargs)
    assert not output.exists()


def test_zero_baseline_cost_has_unknown_savings_and_cannot_select_a_chain(tmp_path):
    import json

    costs = np.zeros_like(COSTS)
    assert select_chain(OUTCOMES, costs, 2, epsilon=0.02, chains=[[0]]) == []
    data = (OUTCOMES, costs, OUTCOMES)
    assert certify_chain([[0]], data, data, 2, epsilon=0.02, delta=0.05) == ([], None)
    frame = synthetic_fixture(100)
    frame["cost_usd"] = 0.0
    result = run_cascade_experiment(frame, "frontier", tmp_path / "run", seeds=[42], catches=[1], epsilons=[0.02])
    assert all(row["savings_mean"] is None for row in result["summary"])
    text = (tmp_path / "run/cascade-summary.json").read_text()
    assert "NaN" not in text
    assert json.loads(text)["summary"][0]["savings_mean"] is None


def test_gate_skips_ineligible_models_at_no_cost():
    eligible = np.zeros(OUTCOMES.shape, dtype=bool)
    eligible[0, 0] = True  # cheap only where it is right
    m = chain_metrics([0], OUTCOMES, COSTS, 2, catch=0.0, eligible=eligible)
    # task0: 1; tasks 1-3 go straight to the frontier: 10 each -> 31 vs 40
    assert m["savings"] == pytest.approx(1 - 31 / 40)
    assert m["degradation_rate"] == 0 and m["accuracy"] == 0.75
    assert m["frontier_call_rate"] == 0.75 and m["mean_calls"] == 1
    everything = chain_metrics([0], OUTCOMES, COSTS, 2, catch=0.0,
                               eligible=np.ones(OUTCOMES.shape, dtype=bool))
    assert everything == chain_metrics([0], OUTCOMES, COSTS, 2, catch=0.0)


def test_gate_thresholds_scores_and_rejects_bad_input():
    from tine.cascade import gate
    scores = np.array([[0.9, 0.2, 0.0], [0.5, 0.5, 0.0]])
    assert gate(scores, None) is None
    assert gate(scores, 0.5).tolist() == [[True, False, False], [True, True, False]]
    for bad in [(None, 0.5), (scores, 1.5), (scores * 2, 0.5), (scores[0], 0.5)]:
        with pytest.raises(ValueError):
            gate(*bad)
    with pytest.raises(ValueError):
        chain_metrics([0], OUTCOMES, COSTS, 2, eligible=OUTCOMES.astype(float))


@pytest.mark.parametrize("candidate", [list, iter])
def test_gated_certification_uses_the_gate_when_the_check_is_weak(candidate):
    from tine.cascade import certify_gated_chain
    n = 400
    outcomes = np.ones((n, 2), dtype=bool)
    outcomes[: n // 4, 0] = False              # cheap model wrong on a quarter
    costs = np.tile([1.0, 10.0], (n, 1))
    passes = np.ones((n, 2), dtype=bool)       # the check catches nothing
    scores = np.where(outcomes, 0.9, 0.1)      # the predictor knows
    part = (outcomes, costs, passes, scores)
    assert certify_gated_chain([[0]], (None,), part, part, 1, epsilon=0.02, delta=0.05) == ([], None, None)
    chain, tau, bound = certify_gated_chain([candidate([0])], (None, 0.5), part, part, 1, epsilon=0.02, delta=0.05)
    assert chain == [0] and tau == 0.5 and bound <= 0.02
    with pytest.raises(ValueError):
        certify_gated_chain([[0]], (), part, part, 1, epsilon=0.02, delta=0.05)


def test_gated_experiment_reports_gated_method(tmp_path):
    frame = synthetic_fixture(n_tasks=400, seed=5)
    result = run_cascade_experiment(frame, "frontier", tmp_path, seeds=range(2), epsilons=(0.02,),
                                    catches=(0.9,), gate_method="logistic")
    runs = pd.read_csv(tmp_path / "cascade-runs.csv")
    assert set(runs.method) == {"uncertified", "certified", "gated_certified"}
    assert runs.loc[runs.method != "gated_certified", "gate_tau"].isna().all()
    assert result["gate"]["method"] == "logistic"
    assert "gated_certified" in (tmp_path / "report.md").read_text()
    # choose / certify / test exclude the tasks the predictor was fitted on
    assert runs.test_tasks.max() < 400 * 0.3
    with pytest.raises(ValueError):
        run_cascade_experiment(frame, "frontier", tmp_path, gate_method="oracle")
    with pytest.raises(ValueError):
        run_cascade_experiment(frame, "frontier", tmp_path, gate_method="knn", gate_thresholds=())


def test_gate_cli(tmp_path, capsys):
    from tine.data import write_outcomes
    write_outcomes(synthetic_fixture(n_tasks=300, seed=6), tmp_path / "o.jsonl")
    main(["cascade", "--input", str(tmp_path / "o.jsonl"), "--frontier", "frontier",
          "--output", str(tmp_path / "out"), "--seeds", "1", "--epsilon", "0.02", "--catch", "0.9",
          "--gate", "knn", "--gate-threshold", "0.7", "0.9"])
    assert "gated_certified" in capsys.readouterr().out


@pytest.mark.parametrize("csv", [
    "model,catch_rate,catch_rate\ncheap,1,0\nmid,1,0\n",
    "model,catch_rate\nextra,cheap,1\nextra,mid,1\n",
    "model,catch_rate\ncheap,True\nmid,False\n",
    "model,catch_rate\ncheap,1\nmid,0\ncheap,0\n",
    "model,catch_rate\ncheap,1\nmid,0\n  ,0\n",
    "model,catch_rate\ncheap,1\nmid\n",
    "model,catch_rate\ncheap,1\nmid,\n",
    "model,catch_rate\ncheap,1\nmid,NaN\n",
    "model,catch_rate\ncheap,1\nmid,inf\n",
    'model,catch_rate\ncheap,1\nmid,"0.8\n',
    "model,catch_rate\ncheap,1\nmid,1.01\n",
    "model,catch_rate\ncheap,1\nmid,-0.1\n",
    "model,catch_rate\n",
    "model,rate\ncheap,1\nmid,1\n",
])
def test_invalid_catch_rates_leave_previous_run_intact(tmp_path, capsys, csv):
    from tine.data import write_outcomes

    source = tmp_path / "outcomes.jsonl"
    write_outcomes(synthetic_fixture(n_tasks=100), source)
    rates = tmp_path / "rates.csv"
    rates.write_text(csv)
    output = tmp_path / "run"
    output.mkdir()
    summary = output / "cascade-summary.json"
    summary.write_text("{}")
    with pytest.raises(SystemExit) as error:
        main(["cascade", "--input", str(source), "--frontier", "frontier", "--output", str(output),
              "--seeds", "1", "--epsilon", "0.04", "--catch", "0.8", "--catch-rates", str(rates)])
    assert error.value.code == 2
    assert "--catch-rates" in capsys.readouterr().err
    assert summary.read_text() == "{}"
    assert list(output.iterdir()) == [summary]


def test_per_model_catch_rates(tmp_path):
    import json

    rng = np.random.default_rng(0)
    passes = simulated_passes(np.zeros((4000, 2), dtype=bool), [1.0, 0.25], rng)
    assert not passes[:, 0].any() and 0.7 < passes[:, 1].mean() < 0.8
    with pytest.raises(ValueError):
        simulated_passes(np.zeros((5, 2), dtype=bool), [1.0], rng)
    frame = synthetic_fixture(n_tasks=200, seed=5)
    rates = {model: 1.0 for model in frame.model.unique() if model != "frontier"}
    result = run_cascade_experiment(frame, "frontier", tmp_path, seeds=range(2), epsilons=(0.02,),
                                    catches=(), catch_rates={**rates, "unused": 0.6, "frontier": 0.2})
    assert result["catch_rates"] == rates
    assert {row["catch"] for row in result["summary"]} == {"per-model"}
    assert all(row["degradation_max"] == 0 for row in result["summary"])
    with pytest.raises(ValueError, match="lack models"):
        run_cascade_experiment(frame, "frontier", tmp_path, catch_rates={"cheap": 0.5})
    (tmp_path / "rates.csv").write_text("model,catch_rate\nmid,0.9\ncheap,0.8\n")
    from tine.data import write_outcomes
    write_outcomes(frame, tmp_path / "o.jsonl")
    main(["cascade", "--input", str(tmp_path / "o.jsonl"), "--frontier", "frontier", "--seeds", "1",
          "--output", str(tmp_path / "out"), "--epsilon", "0.02", "--catch", "1.0",
          "--catch-rates", str(tmp_path / "rates.csv")])
    assert set(pd.read_csv(tmp_path / "out" / "cascade-summary.csv")["catch"]) == {"1.0", "per-model"}
    summary = json.loads((tmp_path / "out" / "cascade-summary.json").read_text())
    assert summary["catch_rates"] == {"cheap": 0.8, "mid": 0.9}


def test_gate_can_use_supplied_embeddings(tmp_path):
    from tine.pipeline import prompt_hash
    frame = synthetic_fixture(n_tasks=300, seed=5)
    tasks = frame.drop_duplicates(["tenant", "task_id"])
    vectors = tmp_path / "vectors.npz"
    np.savez(vectors, tenants=tasks.tenant.to_numpy(dtype=str), task_ids=tasks.task_id.to_numpy(dtype=str),
             prompt_hashes=[prompt_hash(prompt) for prompt in tasks.prompt],
             embeddings=np.random.default_rng(0).normal(size=(len(tasks), 8)))
    result = run_cascade_experiment(frame, "frontier", tmp_path / "out", seeds=[0], epsilons=(0.02,),
                                    catches=(0.9,), gate_method="knn", gate_embeddings=vectors)
    assert result["gate"]["features"] == "supplied_embeddings" and result["gate"]["embedding_sha256"]
    with pytest.raises(ValueError, match="requires a gate method"):
        run_cascade_experiment(frame, "frontier", tmp_path / "out", gate_embeddings=vectors)


# Shortlist rules. Columns: 0 cheap and unreliable (its check passes everything),
# 1 dearer and reliable (its check passes only right answers), 2 frontier.
SHORT_OUTCOMES = np.column_stack([np.arange(10) != 0, np.arange(10) >= 2, np.ones(10, dtype=bool)])
SHORT_COSTS = np.tile([1.0, 3.0, 10.0], (10, 1))
SHORT_PASSES = np.column_stack([np.ones(10, dtype=bool), np.arange(10) >= 2, np.ones(10, dtype=bool)])


def test_savings_shortlist_keeps_the_cheap_unreliable_candidate():
    # With a perfect check the cheap model saves 1 - (1 + 0.1 * 10) / 10 = 80%; the reliable
    # one 1 - (3 + 0.2 * 10) / 10 = 50%. The default rule never looks at the check.
    assert candidate_chains(SHORT_OUTCOMES, SHORT_COSTS, 2, max_length=1, top_k=1) == [[0]]
    assert candidate_chains(SHORT_OUTCOMES, SHORT_COSTS, 2, max_length=1, top_k=1, shortlist="savings",
                            passes=~SHORT_PASSES, epsilon=0.0) == [[0]]
    assert candidate_chains(OUTCOMES, COSTS, 2) == candidate_chains(OUTCOMES, COSTS, 2, shortlist="savings")


def test_measured_shortlist_prefers_the_reliable_candidate():
    # Measured: the cheap model ships its wrong answer on task 0 (degradation 10% > 2%);
    # the reliable one escalates its wrong answers (degradation 0, savings 50%).
    measured = dict(max_length=1, top_k=1, shortlist="measured", passes=SHORT_PASSES)
    assert candidate_chains(SHORT_OUTCOMES, SHORT_COSTS, 2, epsilon=0.02, **measured) == [[1]]
    # A limit loose enough for the cheap model ranks it first again, by savings.
    assert candidate_chains(SHORT_OUTCOMES, SHORT_COSTS, 2, epsilon=0.1, **measured) == [[0]]
    # Both kept when there is room; the reliable one is ranked first.
    assert candidate_chains(SHORT_OUTCOMES, SHORT_COSTS, 2, max_length=1, top_k=2, shortlist="measured",
                            passes=SHORT_PASSES, epsilon=0.02) == [[1], [0]]
    # A candidate that saves nothing alone goes last, even with no degradation.
    never = SHORT_PASSES.copy()
    never[:, 1] = False
    assert candidate_chains(SHORT_OUTCOMES, SHORT_COSTS, 2, max_length=1, top_k=2, shortlist="measured",
                            passes=never, epsilon=0.02) == [[0], [1]]
    with pytest.raises(ValueError, match="measured passes"):
        candidate_chains(SHORT_OUTCOMES, SHORT_COSTS, 2, shortlist="measured", epsilon=0.02)
    with pytest.raises(ValueError, match="measured passes"):
        candidate_chains(SHORT_OUTCOMES, SHORT_COSTS, 2, shortlist="measured", passes=SHORT_PASSES)
    with pytest.raises(ValueError, match="Unknown shortlist"):
        candidate_chains(SHORT_OUTCOMES, SHORT_COSTS, 2, shortlist="best")


def test_measured_shortlist_reads_only_the_choose_part(tmp_path, monkeypatch):
    import tine.cascade as cascade
    from tine.pipeline import complete_tasks

    frame = synthetic_fixture(n_tasks=300, seed=11)
    _, tasks, _ = complete_tasks(frame, "frontier")
    choose = np.random.default_rng(0).choice(3, size=len(tasks), p=[0.4, 0.3, 0.3]) == 0
    noise = np.random.default_rng(1).random(len(frame)) < 0.3
    checks = frame[["task_id", "model"]].assign(passed=frame.success.astype(bool) | noise)
    held_out = checks.task_id.isin(set(tasks.task_id[~choose]))
    flipped = checks.assign(passed=checks.passed.where(~held_out, ~checks.passed))
    original = cascade.candidate_chains

    def run(check_rows, name):
        calls = []

        def spy(outcomes, costs, frontier_index, max_length=3, top_k=8, **options):
            chains = original(outcomes, costs, frontier_index, max_length, top_k, **options)
            calls.append((len(outcomes), options.get("epsilon"), chains))
            return chains
        monkeypatch.setattr(cascade, "candidate_chains", spy)
        result = run_cascade_experiment(frame, "frontier", tmp_path / name, checks=check_rows, seeds=[0],
                                        epsilons=(0.02, 0.1), shortlist="measured")
        return calls, result

    calls, result = run(checks, "a")
    flipped_calls, flipped_result = run(flipped, "b")
    assert [(n, epsilon) for n, epsilon, _ in calls] == [(int(choose.sum()), 0.02), (int(choose.sum()), 0.1)]
    assert calls == flipped_calls  # certify and test check results never reach the shortlist
    assert result["shortlist"] == "measured"
    assert result["summary"] != flipped_result["summary"]  # they do reach certification and scoring
    with pytest.raises(ValueError, match="Unknown shortlist"):
        run_cascade_experiment(frame, "frontier", tmp_path / "c", checks=checks, shortlist="best")


def test_cli_shortlist_option(tmp_path, capsys):
    from tine.data import write_outcomes
    frame = synthetic_fixture(n_tasks=120, seed=6)
    write_outcomes(frame, tmp_path / "o.jsonl")
    frame[["task_id", "model"]].assign(passed=frame.success.astype(bool)).to_csv(tmp_path / "c.csv", index=False)
    main(["cascade", "--input", str(tmp_path / "o.jsonl"), "--frontier", "frontier", "--checks",
          str(tmp_path / "c.csv"), "--output", str(tmp_path / "out"), "--seeds", "2", "--epsilon", "0.02",
          "--shortlist", "measured"])
    assert "Report:" in capsys.readouterr().out
    assert "Shortlist rule `measured`" in (tmp_path / "out" / "report.md").read_text()
    with pytest.raises(SystemExit):
        main(["cascade", "--input", str(tmp_path / "o.jsonl"), "--frontier", "frontier",
              "--output", str(tmp_path / "out2"), "--shortlist", "best"])
