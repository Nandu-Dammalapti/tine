import asyncio
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tine.data import synthetic_fixture, write_outcomes
from tine.policy import freeze_policy
from tine.shadow import CANCELLED_REASON, RATE_LIMITED_REASON, ShadowStore

spec = importlib.util.spec_from_file_location(
    "tine_shadow_replay", Path(__file__).parents[1] / "scripts" / "shadow_replay.py")
replay_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay_module)

POLICY = {"version": 1, "tenant": "acme", "frontier": "big", "guarantee": {"certified": True, "epsilon": 0.04, "delta": 0.05, "bound": 0.03},
          "stages": [{"models": ["a", "b"], "check": "agreement"}]}
PRICES = {"big": {"input_per_million": 10.0, "output_per_million": 10.0},
          "a": {"input_per_million": 1.0, "output_per_million": 1.0},
          "b": {"input_per_million": 1.0, "output_per_million": 1.0}}


@pytest.fixture
def evidence():
    rows = [{"tenant": "acme", "task_id": "t", "prompt": "question", "task_type": "quiz",
             "model": model, "success": True, "cost_usd": 0.0,
             "input_tokens": 100, "output_tokens": 10} for model in PRICES]
    return pd.DataFrame(rows), {("t", model): "A" for model in PRICES}


@pytest.fixture
def frozen_group():
    frame = synthetic_fixture(30)
    checks = frame[["tenant", "task_id", "model"]].assign(passed=True)
    policy = freeze_policy(frame, "frontier", checks, epsilon=0.04, tenant="deployment")
    return frame, policy


@pytest.fixture
def replay_files(frozen_group, tmp_path):
    frame, policy = frozen_group
    paths = {name: tmp_path / filename for name, filename in (
        ("outcomes", "outcomes.jsonl"), ("group-outcomes", "group.jsonl"),
        ("answers", "answers.csv"), ("policy", "policy.json"), ("prices", "prices.json"))}
    for name in ("outcomes", "group-outcomes"):
        write_outcomes(frame, paths[name])
    with paths["answers"].open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task_id", "model", "answer"))
        writer.writerows((row.task_id, row.model, "A") for row in frame.itertuples())
    paths["policy"].write_text(json.dumps(policy))
    paths["prices"].write_text(json.dumps({model: {"input_per_million": 1, "output_per_million": 1}
                                          for model in frame.model.unique()}))
    return paths


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_replay_cli_rejects_nonpositive_limits_before_reading_inputs(limit, tmp_path, capsys):
    output = tmp_path / "report.json"
    output.write_text("previous report")
    arguments = [part for name in ("outcomes", "answers", "policy", "prices")
                 for part in (f"--{name}", str(tmp_path / f"missing-{name}"))]
    with pytest.raises(SystemExit) as error:
        replay_module.main([*arguments, "--limit", limit, "--output", str(output)])
    assert error.value.code == 2
    assert "--limit must be a positive integer" in capsys.readouterr().err
    assert output.read_text() == "previous report"


@pytest.mark.parametrize("limit", [None, 1, 1000])
def test_replay_cli_limits_only_the_selected_held_out_tasks(limit, replay_files, monkeypatch, capsys):
    selected = []

    async def replay(outcomes, answers, policy, prices, task_ids, mode):
        selected.extend(task_ids)
        return {"requests": len(task_ids)}

    monkeypatch.setattr(replay_module, "replay", replay)
    group = replay_module.read_outcomes(replay_files["group-outcomes"])
    policy = json.loads(replay_files["policy"].read_text())
    held_out = sorted(replay_module.test_part(group, policy))
    assert len(held_out) > 1
    arguments = [part for name, path in replay_files.items() for part in (f"--{name}", str(path))]
    if limit is not None:
        arguments += ["--limit", str(limit)]
    replay_module.main(arguments)
    assert selected == held_out[:limit]
    assert json.loads(capsys.readouterr().out)["requests"] == len(selected)


@pytest.mark.parametrize("source", ["outcomes", "group-outcomes", "answers", "policy", "prices"])
@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_replay_output_cannot_replace_recorded_evidence(replay_files, tmp_path, source, alias):
    before = {name: path.read_bytes() for name, path in replay_files.items()}
    output = replay_files[source]
    if alias != "same":
        output = tmp_path / "report.json"
        if alias == "symlink":
            output.symlink_to(replay_files[source])
        else:
            output.hardlink_to(replay_files[source])
    arguments = [part for name, path in replay_files.items() for part in (f"--{name}", str(path))]
    with pytest.raises(ValueError, match="Output must not overwrite"):
        replay_module.main([*arguments, "--output", str(output)])
    assert {name: path.read_bytes() for name, path in replay_files.items()} == before


def test_replay_cli_writes_a_separate_report_and_preserves_inputs(replay_files, tmp_path, capsys):
    before = {name: path.read_bytes() for name, path in replay_files.items()}
    output = tmp_path / "reports" / "report.json"
    arguments = [part for name, path in replay_files.items() for part in (f"--{name}", str(path))]
    replay_module.main([*arguments, "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["requests"] > 0 and "graded" in report
    assert json.loads(capsys.readouterr().out) == report
    assert {name: path.read_bytes() for name, path in replay_files.items()} == before


@pytest.mark.parametrize("seed", [0, np.int64(2**53 + 1)])
def test_frozen_split_survives_json_round_trip(seed):
    from tine.policy import FREEZE_UNCHANGED, dumps, freeze_state

    frame = synthetic_fixture(100)
    checks = frame[["tenant", "task_id", "model"]].assign(passed=True)
    shares = [0.2, 0.4, 0.4]
    policy = freeze_policy(frame, "frontier", checks, epsilon=0.04, seed=seed, fractions=iter(shares))
    saved = json.loads(dumps(policy))
    assert type(saved["provenance"]["seed"]) is int
    assert saved["provenance"]["seed"] == int(seed)
    assert saved["provenance"]["fractions"] == shares
    assert freeze_state(saved) == FREEZE_UNCHANGED
    tasks = sorted(frame.task_id.unique())
    parts = np.random.default_rng(int(seed)).choice(3, size=len(tasks), p=shares)
    expected = {task for task, part in zip(tasks, parts) if part == 2}
    assert saved["estimate"]["test_tasks"] == len(expected)
    assert replay_module.test_part(frame.sample(frac=1, random_state=7), saved) == expected


@pytest.mark.parametrize("field, value", [
    ("seed", None), ("seed", True), ("seed", -1), ("seed", 42.0), ("seed", [42]),
    ("fractions", None), ("fractions", []), ("fractions", [0.5, 0.5, 0]),
    ("fractions", [0.4, 0.3, 0.4]), ("fractions", [True, 0.3, 0.3]),
])
def test_freeze_and_replay_reject_invalid_split_parameters(frozen_group, field, value):
    frame, policy = frozen_group
    checks = frame[["tenant", "task_id", "model"]].assign(passed=True)
    with pytest.raises(ValueError, match=field):
        freeze_policy(frame, "frontier", checks, epsilon=0.04, **{field: value})
    policy["provenance"][field] = value
    with pytest.raises(ValueError, match=field):
        replay_module.test_part(frame, policy)


def test_replay_detects_changed_assignment_even_with_identical_split_counts(frozen_group):
    frame, policy = frozen_group
    # On these 30 tasks both seeds produce 9 choose, 9 certify and 12 test tasks.
    policy["provenance"]["seed"] = 194
    with pytest.raises(ValueError, match="frozen task assignments"):
        replay_module.test_part(frame, policy)


def test_replay_accepts_legacy_policy_without_split_digest(frozen_group):
    frame, policy = frozen_group
    expected = replay_module.test_part(frame, policy)
    del policy["provenance"]["split_sha256"]
    del policy["provenance"]["content_sha256"]
    assert replay_module.test_part(frame, policy) == expected


def test_replay_reconstructs_only_the_frozen_task_groups_test_part(frozen_group):
    frame, policy = frozen_group
    selected = replay_module.test_part(frame, policy)
    assert len(selected) == policy["estimate"]["test_tasks"]
    assert selected == replay_module.test_part(frame.sample(frac=1, random_state=7), policy)
    # The freeze operation deduplicates copied prompts before assigning splits.
    copied = frame.loc[frame.task_id == "synthetic-0"].assign(task_id="zz-copy")
    assert selected == replay_module.test_part(pd.concat([frame, copied], ignore_index=True), policy)


@pytest.mark.parametrize("change, message", [
    ("missing", "task set"), ("replaced", "task set"), ("pending", "task set"),
    ("mixed_tenants", "one tenant"), ("wrong_tenant", "source tenant"),
    ("wrong_type", "task type"), ("no_hash", "provenance"),
])
def test_replay_rejects_group_files_that_cannot_recover_the_original_holdout(frozen_group, change, message):
    frame, policy = frozen_group
    if change == "missing":
        frame = frame.loc[frame.task_id != "synthetic-0"]
    elif change == "replaced":
        frame.loc[frame.task_id == "synthetic-0", "task_id"] = "replacement"
    elif change == "pending":
        frame.loc[frame.task_id == "synthetic-0", "success"] = None
    elif change == "mixed_tenants":
        frame = pd.concat([frame, frame.assign(tenant="other")], ignore_index=True)
    elif change == "wrong_tenant":
        frame = frame.assign(tenant="other")
    elif change == "wrong_type":
        frame = frame.assign(task_type="other")
    elif change == "no_hash":
        del policy["provenance"]["task_ids_sha256"]
    with pytest.raises(ValueError, match=message):
        replay_module.test_part(frame, policy)


def test_replay_cli_rejects_a_changed_holdout_before_replacing_its_report(frozen_group, tmp_path, monkeypatch):
    frame, policy = frozen_group
    paths = {name: tmp_path / name for name in ("outcomes.jsonl", "group.jsonl", "policy.json", "prices.json",
                                               "answers.csv", "report.json")}
    write_outcomes(frame, paths["outcomes.jsonl"])
    write_outcomes(frame.loc[frame.task_id != "synthetic-0"], paths["group.jsonl"])
    paths["policy.json"].write_text(json.dumps(policy))
    paths["prices.json"].write_text("{}")
    paths["answers.csv"].write_text("task_id,model,answer\n")
    paths["report.json"].write_text("previous report\n")

    def unexpected_replay(*args, **kwargs):
        raise AssertionError("Do not replay a misidentified holdout")
    monkeypatch.setattr(replay_module, "replay", unexpected_replay)
    with pytest.raises(ValueError, match="frozen task set"):
        replay_module.main(["--outcomes", str(paths["outcomes.jsonl"]), "--group-outcomes", str(paths["group.jsonl"]),
                            "--policy", str(paths["policy.json"]), "--prices", str(paths["prices.json"]),
                            "--answers", str(paths["answers.csv"]), "--output", str(paths["report.json"])])
    assert paths["report.json"].read_text() == "previous report\n"


@pytest.mark.parametrize("mode", ["shadow", "route"])
@pytest.mark.parametrize("problem, message", [
    ("pending", "Pending success"),
    ("tenants", "one tenant"),
    ("policy_tenant", "policy tenant"),
    ("missing_outcome", "Missing recorded outcome"),
    ("missing_answer", "Missing recorded answer"),
    ("unknown_tokens", "known input_tokens and output_tokens"),
    ("empty", "nonempty unique"),
    ("duplicate", "nonempty unique"),
    ("unknown_task", "Missing recorded outcome"),
])
def test_replay_rejects_incomplete_or_ambiguous_evidence_before_starting(evidence, monkeypatch, mode, problem, message):
    frame, answers = evidence
    policy, tasks = dict(POLICY), ["t"]
    if problem == "pending":
        frame["success"] = frame.success.astype(object)
        frame.loc[0, "success"] = None
    elif problem == "tenants":
        frame = pd.concat([frame, frame.assign(tenant="other")], ignore_index=True)
    elif problem == "policy_tenant":
        policy["tenant"] = "other"
    elif problem == "missing_outcome":
        frame = frame.loc[frame.model != "a"]
    elif problem == "missing_answer":
        del answers[("t", "big")]
    elif problem == "unknown_tokens":
        frame.loc[0, "input_tokens"] = None
    elif problem == "empty":
        tasks = []
    elif problem == "duplicate":
        tasks = ["t", "t"]
    elif problem == "unknown_task":
        tasks = ["unknown"]

    def unexpected_app(*args, **kwargs):
        raise AssertionError("Invalid evidence must be rejected before proxy startup")
    monkeypatch.setattr(replay_module, "create_app", unexpected_app)
    with pytest.raises(ValueError, match=message):
        asyncio.run(replay_module.replay(frame, answers, policy, PRICES, tasks, mode=mode))


@pytest.mark.parametrize("mode", ["shadow", "route"])
@pytest.mark.parametrize("escalate", [False, True])
def test_replay_prices_cached_input_for_each_attempt_and_frontier(evidence, mode, escalate):
    frame, answers = evidence
    frame["input_tokens"] = 1_000_000
    frame["output_tokens"] = 100_000
    frame["cached_tokens"] = frame.model.map({"big": 500_000, "a": 1_000_000, "b": None})
    prices = {**PRICES, "big": {**PRICES["big"], "cached_input_per_million": 2.0},
              "a": {**PRICES["a"], "cached_input_per_million": 0.1}}
    if escalate:
        answers[("t", "b")] = "B"
    result = asyncio.run(replay_module.replay(frame, answers, POLICY, prices, ["t"], mode=mode))
    # Frontier: $5 ordinary + $1 cached + $1 output. Pair: $0.20 for a, $1.10 for b.
    expected = 1.30 + (7.0 if escalate else 0.0)
    if mode == "shadow":
        report = result["shadow_report"]
        assert report["projected_policy_cost_usd"] == pytest.approx(expected)
        assert report["projected_savings_fraction"] == pytest.approx(1 - expected / 7)
    else:
        report = result["ledger"]
        assert report["cost_usd"] == pytest.approx(expected)
        assert report["savings_fraction"] == pytest.approx(1 - expected / 7)
    assert report["frontier_cost_usd"] == pytest.approx(7.0)


@pytest.mark.parametrize("mode", ["shadow", "route"])
@pytest.mark.parametrize("model", ["big", "a"])
def test_replay_requires_a_price_for_recorded_cache_hits(evidence, monkeypatch, mode, model):
    frame, answers = evidence
    frame["cached_tokens"] = (frame.model == model).astype(int)
    monkeypatch.setattr(replay_module, "create_app", lambda *a, **kw: pytest.fail("started proxy"))
    with pytest.raises(ValueError, match=f"cached_input_per_million.*'{model}'"):
        asyncio.run(replay_module.replay(frame, answers, POLICY, PRICES, ["t"], mode=mode))


@pytest.mark.parametrize("mode", ["shadow", "route"])
def test_only_selected_cache_hits_require_a_cache_rate(evidence, mode):
    frame, answers = evidence
    other = frame.assign(task_id="other", prompt="other question", cached_tokens=100)
    frame = pd.concat([frame.assign(cached_tokens=0), other], ignore_index=True)
    result = asyncio.run(replay_module.replay(frame, answers, POLICY, PRICES, ["t"], mode=mode))
    report = result["shadow_report"] if mode == "shadow" else result["ledger"]
    assert report["frontier_cost_usd"] == pytest.approx(0.0011)


@pytest.mark.parametrize("mode", ["shadow", "route"])
@pytest.mark.parametrize("field", ["input_per_million", "output_per_million"])
def test_incomplete_frontier_prices_fail_before_replay(evidence, mode, field):
    frame, answers = evidence
    prices = {**PRICES, "big": dict(PRICES["big"])}
    del prices["big"][field]
    with pytest.raises(ValueError, match="Missing replay prices for model 'big'"):
        asyncio.run(replay_module.replay(frame, answers, POLICY, prices, ["t"], mode=mode))


def test_zero_priced_replay_has_no_defined_savings_fraction(evidence):
    frame, answers = evidence
    prices = {model: {"input_per_million": 0.0, "output_per_million": 0.0} for model in PRICES}
    result = asyncio.run(replay_module.replay(frame, answers, POLICY, prices, ["t"], mode="route"))
    assert result["ledger"]["cost_usd"] == result["ledger"]["frontier_cost_usd"] == 0.0
    assert result["ledger"]["savings_fraction"] is None
    assert result["graded"]["policy_accuracy"] == 1.0


@pytest.mark.parametrize("mode", ["shadow", "route"])
@pytest.mark.parametrize("recorded_tenant", ["acme", "deployment", "unrelated"])
def test_replay_honors_the_frozen_source_and_deployment_tenants(evidence, mode, recorded_tenant):
    frame, answers = evidence
    frame["tenant"] = recorded_tenant
    policy = {**POLICY, "tenant": "deployment", "provenance": {"outcomes_tenant": "acme"}}
    run = replay_module.replay(frame, answers, policy, PRICES, ["t"], mode=mode)
    if recorded_tenant == "unrelated":
        with pytest.raises(ValueError, match="policy tenant"):
            asyncio.run(run)
    else:
        result = asyncio.run(run)
        assert result["requests"] == 1
        assert result["graded"] == {"policy_accuracy": 1.0, "frontier_accuracy": 1.0, "degradation_rate": 0.0}


@pytest.mark.parametrize("contents, message", [
    ("task_id,model,answer\nt,big,A\nt,big,B\n", "Duplicate recorded answer"),
    ("task_id,model,answer\nt,big,A,extra\n", "fields; expected"),
    ("task_id,model,answer\nt,big\n", "fields; expected"),
    ("task_id,model,answer,answer\nt,big,A,B\n", "unique columns"),
    ("task_id,model\nt,big\n", "require task_id"),
])
def test_recorded_answer_csv_rejects_ambiguous_evidence(tmp_path, contents, message):
    path = tmp_path / "answers.csv"
    path.write_text(contents)
    with pytest.raises(ValueError, match=message):
        replay_module.read_answers(path)


def test_replay_reads_long_quoted_answers_and_restores_csv_limit(tmp_path):
    path = tmp_path / "answers.csv"
    previous_limit = csv.field_size_limit()
    answer = 'λ, "quoted"\r\n' * 12000 + "last line"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tenant", "task_id", "model", "answer"))
        writer.writerow(("acme", "001", "big", answer))
        writer.writerow(("acme", "002", "big", ""))
    assert replay_module.read_answers(path, tenant="acme") == {("001", "big"): answer, ("002", "big"): ""}
    assert csv.field_size_limit() == previous_limit


@pytest.mark.parametrize("bad_row, message", [
    ("acme,001,big,again", "Duplicate recorded answer"),
    ("other,002,big,B", "outcomes' tenant"),
    ('acme,002,big,"unfinished', "Malformed CSV"),
    ("acme,002,big", "fields; expected"),
])
def test_replay_restores_field_limit_after_invalid_evidence(tmp_path, bad_row, message):
    path = tmp_path / "answers.csv"
    previous_limit = csv.field_size_limit()
    path.write_text("tenant,task_id,model,answer\nacme,001,big," + "a" * 150000 + "\n" + bad_row + "\n")
    with pytest.raises(ValueError, match=message):
        replay_module.read_answers(path, tenant="acme")
    assert csv.field_size_limit() == previous_limit


def test_recorded_answer_csv_preserves_literal_text_and_empty_answers(tmp_path):
    path = tmp_path / "answers.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerows([("task_id", "model", "answer"), ("001", "NA", ""),
                          ("null", "big", 'Explain "λ",\nthen answer')])
    assert replay_module.read_answers(path) == {("001", "NA"): "", ("null", "big"): 'Explain "λ",\nthen answer'}


@pytest.mark.parametrize("tenants", [("other",), ("acme", "other"), ("",), (" ",)])
def test_recorded_answers_reject_mismatched_or_missing_explicit_tenants(tmp_path, tenants):
    path = tmp_path / "answers.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tenant", "task_id", "model", "answer"))
        writer.writerows((tenant, f"t{index}", "big", "A") for index, tenant in enumerate(tenants))
    with pytest.raises(ValueError, match="tenant"):
        replay_module.read_answers(path, tenant="acme")


def test_recorded_answers_keep_matching_literal_tenants(tmp_path):
    path = tmp_path / "answers.csv"
    path.write_text("tenant,task_id,model,answer\nNA,001,big,A\n")
    assert replay_module.read_answers(path, tenant="NA") == {("001", "big"): "A"}


def test_replay_cli_matches_answers_to_source_outcomes_before_starting(evidence, tmp_path, monkeypatch):
    frame, _ = evidence
    outcomes, answers, policy, prices = [tmp_path / name for name in (
        "outcomes.jsonl", "answers.csv", "policy.json", "prices.json")]
    write_outcomes(frame, outcomes)
    answers.write_text("tenant,task_id,model,answer\ndeployment,t,big,A\n")
    policy.write_text(json.dumps({**POLICY, "tenant": "deployment", "provenance": {"outcomes_tenant": "acme"}}))
    prices.write_text("{}")

    def unexpected_replay(*args, **kwargs):
        raise AssertionError("Answers must be checked against their outcome tenant first")
    monkeypatch.setattr(replay_module, "replay", unexpected_replay)
    with pytest.raises(ValueError, match="tenant"):
        replay_module.main(["--outcomes", str(outcomes), "--answers", str(answers),
                            "--policy", str(policy), "--prices", str(prices)])


def test_failed_shadow_write_cannot_turn_a_loss_into_a_frontier_grade(evidence, monkeypatch, tmp_path):
    frame, answers = evidence
    frame["success"] = frame.model == "big"
    answers[("t", "big")] = "B"
    paths = {name: tmp_path / name for name in ("outcomes.jsonl", "answers.csv", "policy.json", "prices.json")}
    write_outcomes(frame, paths["outcomes.jsonl"])
    with paths["answers.csv"].open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task_id", "model", "answer"))
        writer.writerows((task, model, answer) for (task, model), answer in answers.items())
    paths["policy.json"].write_text(json.dumps(POLICY))
    paths["prices.json"].write_text(json.dumps(PRICES))
    output = tmp_path / "report.json"
    arguments = [part for path in paths.values() for part in (f"--{path.stem}", str(path))]
    replay_module.main([*arguments, "--output", str(output)])
    original = output.read_bytes()
    assert json.loads(original)["graded"]["degradation_rate"] == 1.0

    def fail_write(self, **kwargs):
        raise OSError("shadow storage unavailable")

    monkeypatch.setattr(ShadowStore, "record", fail_write)
    with pytest.raises(ValueError, match="Incomplete shadow replay"):
        replay_module.main([*arguments, "--output", str(output)])
    assert output.read_bytes() == original


@pytest.mark.parametrize("change", [CANCELLED_REASON, RATE_LIMITED_REASON, "wrong_id"])
def test_shadow_replay_requires_completed_runs_for_the_requested_ids(evidence, monkeypatch, change):
    frame, answers = evidence
    record = ShadowStore.record

    def altered_record(self, **kwargs):
        if change == "wrong_id":
            kwargs["request_id"] = "different-request"
        else:
            kwargs["skip_reason"] = change
        record(self, **kwargs)

    monkeypatch.setattr(ShadowStore, "record", altered_record)
    with pytest.raises(ValueError, match="Incomplete shadow replay"):
        asyncio.run(replay_module.replay(frame, answers, POLICY, PRICES, ["t"]))


@pytest.mark.parametrize("frontier_only", [False, True])
def test_shadow_replay_grades_real_fallback_and_frontier_only_policies(evidence, frontier_only):
    frame, answers = evidence
    answers[("t", "a")] = "disagree"
    frame["success"] = frame.model != "big"
    policy = {**POLICY, "stages": [], "guarantee": {"certified": False}} if frontier_only else POLICY
    result = asyncio.run(replay_module.replay(frame, answers, policy, PRICES, ["t"]))
    assert result["shadow_report"]["shadowed_requests"] == (0 if frontier_only else 1)
    assert result["graded"] == {"policy_accuracy": 0.0, "frontier_accuracy": 0.0, "degradation_rate": 0.0}


def test_replay_reports_savings_and_grades_from_recorded_answers():
    truth = "ABCD"
    given = {"big": "ABCA", "a": "ABDD", "b": "ABCD"}  # the pair agrees on tasks 1, 2 and 4
    rows, answers = [], {}
    for model, letters in given.items():
        for index, letter in enumerate(letters):
            task_id = f"t{index}"
            rows.append({"tenant": "acme", "task_id": task_id, "prompt": f"question {index}", "task_type": "quiz",
                         "model": model, "success": letter == truth[index], "cost_usd": 0.0,
                         "input_tokens": 1_000_000, "output_tokens": 0})
            answers[(task_id, model)] = letter
    frame = pd.DataFrame(rows)
    tasks = [f"t{index}" for index in range(4)]
    routed = asyncio.run(replay_module.replay(frame, answers, POLICY, PRICES, tasks, mode="route"))
    assert routed["ledger"]["served_by_cheaper_models_share"] == 0.75
    assert routed["ledger"]["cost_usd"] == pytest.approx(18.0) and routed["ledger"]["savings_fraction"] == pytest.approx(0.55)
    assert routed["graded"] == {"policy_accuracy": 1.0, "frontier_accuracy": 0.75, "degradation_rate": 0.0}
    result = asyncio.run(replay_module.replay(pd.DataFrame(rows), answers, POLICY, PRICES,
                                              [f"t{index}" for index in range(4)]))
    report = result["shadow_report"]
    assert report["shadowed_requests"] == 4 and report["policy_would_accept"] == 3
    assert report["accepted_matching_frontier"] == 2  # task 4: the pair says D, the frontier said A
    # Frontier: 4 x $10. Policy: 4 x $2 for the pair, plus $10 on the one task it escalates.
    assert report["projected_policy_cost_usd"] == pytest.approx(18.0)
    assert report["projected_savings_fraction"] == pytest.approx(1 - 18 / 40)
    # Task 3 escalates to the frontier (right); on task 4 the pair is right and the frontier wrong.
    assert result["graded"] == {"policy_accuracy": 1.0, "frontier_accuracy": 0.75, "degradation_rate": 0.0}
