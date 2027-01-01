import csv
import json

import numpy as np
import pandas as pd
import pytest

from tine.data import (
    import_llmrouterbench,
    read_outcomes,
    synthetic_fixture,
    validate_outcomes,
    write_outcomes,
)


def test_categorical_outcomes_validate_only_observed_values():
    frame = synthetic_fixture(3)
    frame["success"] = pd.Categorical(["true", "false", None] * 3, categories=["false", "true", "ungraded"])
    result = validate_outcomes(frame)
    assert result["success"].tolist() == [True, False, None] * 3
    with pytest.raises(ValueError, match="Pending"):
        validate_outcomes(frame, require_known=True)
    frame.loc[0, "success"] = "ungraded"
    with pytest.raises(ValueError, match="success"):
        validate_outcomes(frame)


@pytest.mark.parametrize("column,value", [("tenant", "acme"), ("task_type", "code"),
                                          ("cost_usd", 0.01), ("input_tokens", 12)])
def test_single_category_columns_are_validated_like_plain_values(column, value):
    frame = synthetic_fixture(3)
    frame[column] = value
    categorical = frame.astype({column: "category"})
    pd.testing.assert_frame_equal(validate_outcomes(categorical), validate_outcomes(frame), check_dtype=False)
    assert isinstance(categorical[column].dtype, pd.CategoricalDtype)


@pytest.mark.parametrize("column,value", [("tenant", 1), ("task_type", " "), ("cost_usd", True)])
def test_invalid_categorical_values_are_not_coerced(column, value):
    frame = synthetic_fixture(3)
    frame[column] = value
    with pytest.raises(ValueError, match=column):
        validate_outcomes(frame.astype({column: "category"}))


def test_fixture_is_reproducible_and_has_complete_model_outcomes():
    frame = synthetic_fixture(50, seed=7)
    pd.testing.assert_frame_equal(frame, synthetic_fixture(50, seed=7))
    assert len(frame) == 150
    assert frame.groupby("task_id")["model"].nunique().eq(3).all()
    assert set(frame["cost_source"]) == {"synthetic"}


@pytest.mark.parametrize("suffix", [".csv", ".jsonl"])
def test_roundtrip_keeps_unknown_outcomes_and_false_labels(tmp_path, suffix):
    frame = synthetic_fixture(4)
    frame.loc[0, "success"] = None
    frame.loc[1, "success"] = False
    path = tmp_path / ("outcomes" + suffix)
    write_outcomes(frame, path)
    loaded = read_outcomes(path)
    assert pd.isna(loaded.loc[0, "success"])
    assert loaded.loc[1, "success"] is False
    with pytest.raises(ValueError, match="Pending"):
        read_outcomes(path, require_known=True)


@pytest.mark.parametrize("suffix", [".csv", ".jsonl", ".ndjson"])
def test_roundtrip_preserves_recorded_costs_and_measurements(tmp_path, suffix):
    frame = synthetic_fixture(2)
    frame["cost_usd"] = [1.234567890123456e-8, 1.234567890123456e-11, 1.234567890123456e-18] * 2
    frame["latency_ms"] = [0.1234567890123456, np.nan, 12345.67890123456] * 2
    frame["input_tokens"] = [123456789012345, 456, 789] * 2
    path = tmp_path / ("outcomes" + suffix)
    write_outcomes(frame, path)
    loaded = read_outcomes(path)
    np.testing.assert_array_equal(loaded.cost_usd, frame.cost_usd)
    np.testing.assert_array_equal(loaded.latency_ms, frame.latency_ms)
    np.testing.assert_array_equal(loaded.input_tokens, frame.input_tokens)


@pytest.mark.parametrize("text", ["NA", "N/A", "null", "NULL", "NaN", "None", "001", "123", "true",
                                  'Explain "λ",\nthen return 1', "first\r\nsecond", "first\rsecond"])
def test_csv_roundtrip_preserves_text_fields(tmp_path, text):
    frame = synthetic_fixture(1).iloc[[0]].copy()
    text_columns = ["tenant", "task_id", "prompt", "task_type", "model"]
    for column in text_columns:
        frame[column] = text
    frame["success"] = None
    frame["input_tokens"] = np.nan
    frame["timestamp"] = None
    path = tmp_path / "outcomes.csv"
    write_outcomes(frame, path)
    loaded = read_outcomes(path)
    assert loaded[text_columns].iloc[0].tolist() == [text] * len(text_columns)
    assert loaded[["success", "input_tokens", "timestamp"]].isna().all().all()


def test_jsonl_roundtrip_preserves_timestamps_and_nullable_provenance(tmp_path):
    frame = synthetic_fixture(1).iloc[[0]].copy()
    timestamp = pd.Timestamp("2026-11-07T09:00:00.123456+00:00")
    frame["timestamp"] = timestamp
    frame["source_metadata"] = [{
        "score": np.float64(0.1234567890123456),
        "attempts": np.int64(2),
        "checks": [np.bool_(True), None, np.nan, pd.NA],
        "measurements": np.array([0.1234567890123456, np.nan]),
    }]
    path = tmp_path / "outcomes.jsonl"
    write_outcomes(frame, path)
    loaded = read_outcomes(path)
    assert pd.Timestamp(loaded.loc[0, "timestamp"]) == timestamp
    assert loaded.loc[0, "source_metadata"] == {
        "score": 0.1234567890123456, "attempts": 2,
        "checks": [True, None, None, None],
        "measurements": [0.1234567890123456, None],
    }
    assert "NaN" not in path.read_text()


@pytest.mark.parametrize("suffix", [".jsonl", ".ndjson"])
def test_json_lines_preserve_unicode_separators_inside_records(tmp_path, suffix):
    frame = synthetic_fixture(1)
    text = "First line\u2028second line\u2029next paragraph\u0085last line"
    frame["prompt"] = text
    frame["source_metadata"] = [{"note": text} for _ in range(len(frame))]
    path = tmp_path / ("outcomes" + suffix)
    write_outcomes(frame, path)

    loaded = read_outcomes(path)

    assert loaded["prompt"].tolist() == [text] * len(frame)
    assert loaded["source_metadata"].tolist() == frame["source_metadata"].tolist()


@pytest.mark.parametrize("column,value", [
    ("cost_usd", -1), ("cost_usd", np.inf), ("cost_usd", np.nan),
    ("input_tokens", 1.5), ("cached_tokens", 10000), ("latency_ms", -1),
    ("success", "ungraded"), ("success", 0.5), ("prompt", ""),
])
def test_invalid_measurements_are_rejected(column, value):
    frame = synthetic_fixture(2)
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_outcomes(frame)


def test_duplicate_model_outcome_and_conflicting_prompts_are_rejected():
    frame = synthetic_fixture(2)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_outcomes(pd.concat([frame, frame.iloc[[0]]]))
    frame.loc[0, "prompt"] = "different request"
    with pytest.raises(ValueError, match="Conflicting prompt"):
        validate_outcomes(frame)


@pytest.mark.parametrize("prefix", ["", "\ufeff\n \n"])
@pytest.mark.parametrize("column", ["tenant", "success", "cost_usd", "prompt"])
def test_duplicate_columns_fail_before_csv_parsing_or_export(tmp_path, column, prefix):
    frame = synthetic_fixture(1)
    duplicate = pd.concat([frame, frame[[column]]], axis=1)
    source = tmp_path / "ambiguous.csv"
    source.write_text(prefix + duplicate.to_csv(index=False))
    with pytest.raises(ValueError, match="unique column"):
        read_outcomes(source)
    with pytest.raises(ValueError, match="unique column"):
        validate_outcomes(duplicate)
    target = tmp_path / "previous.jsonl"
    target.write_text("preserve previous output")
    with pytest.raises(ValueError, match="unique column"):
        write_outcomes(duplicate, target)
    assert target.read_text() == "preserve previous output"


@pytest.mark.parametrize("header,row", [
    ("tenant,task_id,prompt,task_type,model,success,cost_usd", "ignored,a,id,question,quiz,cheap,true,1"),
    ("tenant,task_id,prompt,task_type,model,success,cost_usd,timestamp", "a,id,question,quiz,cheap,true,1"),
])
def test_csv_outcomes_reject_rows_that_do_not_match_the_header(tmp_path, header, row):
    path = tmp_path / "outcomes.csv"
    path.write_text(header + "\n" + row + "\n")
    with pytest.raises(ValueError, match="CSV.*fields"):
        read_outcomes(path)


def test_csv_structure_validation_preserves_long_prompts_and_field_limit(tmp_path):
    previous_limit = csv.field_size_limit()
    frame = synthetic_fixture(1).iloc[[0]].copy()
    prompt = ('quoted "text",\n' * 20000) + "end"
    frame["prompt"] = prompt
    path = tmp_path / "long.csv"
    write_outcomes(frame, path)
    assert read_outcomes(path).prompt.tolist() == [prompt]
    assert csv.field_size_limit() == previous_limit
    path.write_text("tenant,tenant\na,b\n")
    with pytest.raises(ValueError, match="unique columns"):
        read_outcomes(path)
    assert csv.field_size_limit() == previous_limit


@pytest.mark.parametrize("suffix", [".json", ".jsonl", ".ndjson"])
def test_duplicate_json_labels_are_not_silently_overwritten(tmp_path, suffix):
    record = synthetic_fixture(1).iloc[0].to_dict()
    raw = json.dumps(record)
    raw = raw[:-1] + ', "success": false}'
    path = tmp_path / ("ambiguous" + suffix)
    path.write_text("[" + raw + "]" if suffix == ".json" else raw + "\n")
    with pytest.raises(ValueError, match="Duplicate JSON"):
        read_outcomes(path)


def test_upstream_duplicate_score_keeps_existing_output(tmp_path):
    source = tmp_path / "results.json"
    source.write_text('{"dataset_name":"coding","split":"test","model_name":"cheap",'
                      '"records":[{"index":1,"prompt":"Add one", "score":0,"score":1,"cost":0.01}]}')
    target = tmp_path / "outcomes.jsonl"
    target.write_text("preserve previous output")
    with pytest.raises(ValueError, match="Duplicate JSON"):
        import_llmrouterbench(source, target)
    assert target.read_text() == "preserve previous output"


@pytest.mark.parametrize("column", ["cost_usd", "input_tokens", "output_tokens", "cached_tokens", "latency_ms"])
@pytest.mark.parametrize("value", [False, True])
def test_import_rejects_boolean_measurements(tmp_path, column, value):
    records = synthetic_fixture(2).to_dict(orient="records")
    records[0][column] = value
    path = tmp_path / "outcomes.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    with pytest.raises(ValueError, match=column):
        read_outcomes(path)


def test_nullable_numpy_measurements_keep_unknowns_and_reject_booleans():
    frame = synthetic_fixture(2)
    frame["input_tokens"] = pd.Series([pd.NA, 100, 100, 100, 100, 100], dtype="Int64")
    assert pd.isna(validate_outcomes(frame).loc[0, "input_tokens"])
    frame["input_tokens"] = frame["input_tokens"].astype(object)
    frame.loc[1, "input_tokens"] = np.bool_(False)
    with pytest.raises(ValueError, match="input_tokens"):
        validate_outcomes(frame)


@pytest.mark.parametrize("column", ["cost_usd", "input_tokens", "output_tokens", "cached_tokens", "latency_ms"])
def test_complex_measurements_are_not_silently_converted_to_real(column):
    frame = synthetic_fixture(2)
    frame[column] = frame[column].astype(complex) + 2j
    with pytest.raises(ValueError, match=column):
        validate_outcomes(frame)


@pytest.mark.parametrize("suffix", [".csv", ".jsonl"])
def test_failed_outcome_encoding_preserves_existing_file(tmp_path, suffix):
    path = tmp_path / ("outcomes" + suffix)
    frame = synthetic_fixture(2)
    write_outcomes(frame, path)
    previous = path.read_bytes()
    frame["prompt"] = "invalid\ud800"
    with pytest.raises(UnicodeEncodeError):
        write_outcomes(frame, path)
    assert path.read_bytes() == previous


def test_failed_outcome_publication_preserves_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "outcomes.jsonl"
    frame = synthetic_fixture(2)
    write_outcomes(frame, path)
    previous = path.read_bytes()

    def fail_replace(*args):
        raise OSError("disk failure")

    monkeypatch.setattr("tine.artifacts.os.replace", fail_replace)
    with pytest.raises(OSError, match="disk failure"):
        write_outcomes(synthetic_fixture(3), path)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def _result_file(root, *, score=1, cost=0.01, dataset="humaneval", model="small", run="20260101_000000"):
    path = root / dataset / "test" / model / f"{run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_name": dataset, "split": "test", "model_name": model,
        "cost": 99.0,
        "records": [{"index": 0, "origin_query": "Implement add(a, b)", "prompt": "model-specific wrapper",
                     "score": score, "cost": cost, "prompt_tokens": 12, "completion_tokens": 8}],
    }
    path.write_text(json.dumps(payload))
    return path


def test_upstream_adapter_preserves_costs_and_alignment_without_inventing_measurements(tmp_path):
    _result_file(tmp_path, model="small")
    _result_file(tmp_path, model="large", cost=0.02)
    _result_file(tmp_path, dataset="mbpp", model="large", cost=0.03)
    frame = import_llmrouterbench(tmp_path)
    assert set(frame["task_id"]) == {"humaneval:test:0", "mbpp:test:0"}
    assert frame["prompt"].eq("Implement add(a, b)").all()
    assert sorted(frame["cost_usd"]) == [0.01, 0.02, 0.03]
    assert frame["cached_tokens"].isna().all()
    assert frame["latency_ms"].isna().all()
    assert frame["source_sha256"].str.len().eq(64).all()


def test_fractional_score_needs_explicit_label_policy(tmp_path):
    path = _result_file(tmp_path, score=0.8)
    with pytest.raises(ValueError, match="success must"):
        import_llmrouterbench(path)
    frame = import_llmrouterbench(path, score_threshold=0.9)
    assert frame.loc[0, "success"] is False
    assert frame.loc[0, "source_score"] == 0.8


def test_null_label_is_pending_and_missing_cost_never_uses_aggregate(tmp_path):
    path = _result_file(tmp_path, score=None)
    assert import_llmrouterbench(path)["success"].isna().all()
    _result_file(tmp_path, score=1, cost=None)
    with pytest.raises(ValueError, match="per-record cost"):
        import_llmrouterbench(path)


def test_multiple_runs_require_explicit_latest_selection(tmp_path):
    _result_file(tmp_path, score=0)
    _result_file(tmp_path, score=1, run="20260201_000000")
    with pytest.raises(ValueError, match="Multiple recorded runs"):
        import_llmrouterbench(tmp_path)
    frame = import_llmrouterbench(tmp_path, run_selection="latest")
    assert len(frame) == 1 and frame.loc[0, "success"] is True


@pytest.mark.parametrize("newest_folder", ["a", "m", "z"])
def test_latest_import_ignores_ties_between_older_runs_in_any_folder_order(tmp_path, newest_folder):
    for folder in ("b", "y"):
        _result_file(tmp_path / folder, score=0)
    newest = _result_file(tmp_path / newest_folder, score=1, run="20260201_000000")
    frame = import_llmrouterbench(tmp_path, run_selection="latest")
    assert frame.source_path.tolist() == [str(newest)]
    assert frame.success.tolist() == [True]
    assert frame.timestamp.tolist() == ["2026-02-01T00:00:00+00:00"]


@pytest.mark.parametrize("other_run", ["20260201_000000", "undated"])
def test_latest_import_requires_unique_dated_winner_per_model(tmp_path, other_run):
    _result_file(tmp_path / "a", run="20260201_000000")
    _result_file(tmp_path / "b", run=other_run)
    _result_file(tmp_path / "c", model="large", run="20260301_000000")
    _result_file(tmp_path / "d", run="20260101_000000")
    with pytest.raises(ValueError, match="Ambiguous run timestamps.*small"):
        import_llmrouterbench(tmp_path, run_selection="latest")


def test_empty_latest_run_cannot_silently_remove_a_model_or_replace_output(tmp_path):
    _result_file(tmp_path, model="large")
    _result_file(tmp_path, model="small")
    latest = _result_file(tmp_path, model="small", run="20260201_000000")
    latest.write_text(json.dumps({**json.loads(latest.read_text()), "records": []}))
    target = tmp_path / "outcomes.jsonl"
    target.write_text("previous import\n")
    with pytest.raises(ValueError, match="small.*no records"):
        import_llmrouterbench(tmp_path, target, run_selection="latest")
    assert target.read_text() == "previous import\n"
    assert import_llmrouterbench(tmp_path, model="large").model.tolist() == ["large"]
    newest = _result_file(tmp_path, model="small", run="20260301_000000")
    selected = import_llmrouterbench(tmp_path, run_selection="latest")
    assert selected.loc[selected.model == "small", "source_path"].tolist() == [str(newest)]


def test_import_cli_reports_unmatched_filters_without_overwriting_output(tmp_path, capsys):
    from tine.__main__ import main

    _result_file(tmp_path)
    target = tmp_path / "outcomes.jsonl"
    target.write_text("previous import\n")
    with pytest.raises(SystemExit) as error:
        main(["import-llmrouterbench", "--input", str(tmp_path), "--model", "missing",
              "--output", str(target)])
    assert error.value.code == 2
    assert "No matching" in capsys.readouterr().err
    assert target.read_text() == "previous import\n"


def test_import_cli_refuses_to_replace_a_single_input_bundle(tmp_path, capsys):
    from tine.__main__ import main

    path = _result_file(tmp_path).rename(tmp_path / "bundle.jsonl")
    original = path.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(["import-llmrouterbench", "--input", str(path), "--output", str(path)])
    assert error.value.code == 2
    assert "--output conflicts with input" in capsys.readouterr().err
    assert path.read_bytes() == original


def _outcomes(dataset, models, n_tasks, cost=0.01):
    return pd.DataFrame([
        {"tenant": "benchmark", "task_id": f"{dataset}:test:{i}", "prompt": f"{dataset} task {i}",
         "task_type": dataset, "model": model, "success": (i + j) % 2 == 0,
         "cost_usd": 0.0 if model == "unpriced" else cost}
        for i in range(n_tasks) for j, model in enumerate(models)
    ])


def test_pool_excludes_a_single_model_name_literally():
    from tine.data import combine_outcomes

    rows = _outcomes("coding", ["openrouter", "o", "OpenRouter"], 2)
    pooled, report = combine_outcomes([rows], exclude_models="openrouter")
    assert set(pooled.model) == {"o", "OpenRouter"}
    assert report["models_dropped"] == {"openrouter": "excluded_by_request"}
    assert report["unmatched_exclusions"] == []


@pytest.mark.parametrize("names", [None, 123, "", "  ", ["ok", None], [["nested"]], b"small"])
def test_pool_rejects_invalid_model_exclusions(names):
    from tine.data import combine_outcomes

    with pytest.raises(ValueError, match="exclude_models"):
        combine_outcomes([_outcomes("coding", ["big", "small"], 2)], exclude_models=names)


@pytest.mark.parametrize("flag", ["false", "true", 0, 1, None])
def test_pool_requires_boolean_unpriced_model_option(flag):
    from tine.data import combine_outcomes

    with pytest.raises(ValueError, match="keep_unpriced_models"):
        combine_outcomes([_outcomes("coding", ["big", "unpriced"], 2)], keep_unpriced_models=flag)


def test_pool_cli_reports_requested_and_unmatched_exclusions(tmp_path, capsys):
    from tine.__main__ import main

    first, second, output = (tmp_path / name for name in ("a.jsonl", "b.jsonl", "pool.jsonl"))
    write_outcomes(_outcomes("a", ["big", "unpriced", "only-a"], 2), first)
    write_outcomes(_outcomes("b", ["big", "unpriced"], 2), second)
    args = ["combine-outcomes", "--input", str(first), str(second), "--output", str(output)]
    main([*args, "--exclude-model", "unpriced", "--exclude-model", "only-a",
          "--exclude-model", "typo", "--exclude-model", "typo"])
    report = json.loads(capsys.readouterr().out)
    assert report["models_dropped"] == {"unpriced": "excluded_by_request", "only-a": "excluded_by_request"}
    assert report["unmatched_exclusions"] == ["typo"]
    assert set(read_outcomes(output).model) == {"big"}
    previous = output.read_bytes()
    with pytest.raises(SystemExit) as error:
        main([*args, "--exclude-model", " "])
    assert error.value.code == 2
    assert "--exclude-model" in capsys.readouterr().err
    assert output.read_bytes() == previous


def test_combine_outcomes_pools_groups_and_drops_unusable_models(tmp_path):
    from tine.__main__ import main
    from tine.data import combine_outcomes

    first = _outcomes("humaneval", ["big", "small", "unpriced", "only-here"], 3)
    second = _outcomes("mbpp", ["big", "small", "unpriced"], 2)
    frame, report = combine_outcomes([first, second], task_type="coding")
    assert set(frame.task_type) == {"coding"}
    assert set(frame.source_task_type) == {"humaneval", "mbpp"}
    assert report["tasks_by_source"] == {"humaneval": 3, "mbpp": 2}
    assert report["models_kept"] == ["big", "small"]
    assert report["models_dropped"] == {"only-here": "missing_from_some_inputs",
                                        "unpriced": "cost_not_recorded_all_zero"}
    kept, _ = combine_outcomes([first, second], keep_unpriced_models=True, exclude_models=["small"])
    assert sorted(kept.model.unique()) == ["big", "unpriced"]
    assert set(kept.task_type) == {"humaneval", "mbpp"}

    paths = []
    for name, part in (("a.jsonl", first), ("b.jsonl", second)):
        write_outcomes(part, tmp_path / name)
        paths.append(str(tmp_path / name))
    main(["combine-outcomes", "--input", *paths, "--output", str(tmp_path / "c.jsonl"),
          "--task-type", "coding"])
    assert len(read_outcomes(tmp_path / "c.jsonl")) == 5 * 2


@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
@pytest.mark.parametrize("reverse", [False, True])
def test_incremental_pooling_retains_every_source_after_reload(tmp_path, suffix, reverse):
    from tine.data import combine_outcomes

    first = _outcomes("humaneval", ["big", "small"], 3)
    second = _outcomes("mbpp", ["big", "small"], 2)
    third = _outcomes("swe-bench", ["big", "small"], 4)
    pooled, _ = combine_outcomes([first, second], task_type="coding")
    path = tmp_path / ("pooled" + suffix)
    write_outcomes(pooled, path)
    inputs = [read_outcomes(path), third]
    if reverse:
        inputs.reverse()
    result, report = combine_outcomes(inputs, task_type="all-coding")
    assert report["tasks_by_source"] == {"humaneval": 3, "mbpp": 2, "swe-bench": 4}
    assert result.source_task_type.notna().all()
    assert set(result.task_type) == {"all-coding"}
    assert "source_task_type" not in third  # caller's source data stays unchanged
    assert set(pooled.source_task_type) == {"humaneval", "mbpp"}
    direct, _ = combine_outcomes([first, second, third], task_type="all-coding")
    columns = ["task_id", "model", "success", "cost_usd", "task_type", "source_task_type"]
    pd.testing.assert_frame_equal(result[columns].sort_values(["task_id", "model"]).reset_index(drop=True),
                                  direct[columns].sort_values(["task_id", "model"]).reset_index(drop=True))


def test_pool_coverage_partitions_input_tasks_by_original_source(tmp_path, capsys):
    from tine.__main__ import main

    first = _outcomes("a", ["big", "small", "unpriced"], 5)
    # Five tasks: fully graded, missing, pending, missing and pending, filtered out.
    first = first.drop(index=[4, 9, 12, 13])
    first["success"] = first.success.astype(object)
    first.loc[[7, 10], "success"] = None
    removed = _outcomes("b", ["only-here"], 2)
    second = _outcomes("c", ["big", "small"], 1)
    write_outcomes(pd.concat([first, removed]), tmp_path / "one.jsonl")
    write_outcomes(second, tmp_path / "two.jsonl")
    output = tmp_path / "out.jsonl"
    main(["combine-outcomes", "--input", str(tmp_path / "one.jsonl"), str(tmp_path / "two.jsonl"),
          "--task-type", "pooled", "--output", str(output)])
    report = json.loads(capsys.readouterr().out)
    assert report["tasks_by_source"] == {"a": 4, "c": 1}
    assert report["coverage_by_source"] == {
        "a": {"filtered_out": 1, "missing_models": 2, "pending_only": 1, "fully_graded": 1},
        "b": {"filtered_out": 2, "missing_models": 0, "pending_only": 0, "fully_graded": 0},
        "c": {"filtered_out": 0, "missing_models": 0, "pending_only": 0, "fully_graded": 1},
    }
    pooled = read_outcomes(output)
    assert len(pooled) == 8 and pooled.success.isna().sum() == 2
    assert set(pooled.task_type) == {"pooled"}


def test_pool_coverage_uses_each_tenants_retained_models():
    from tine.data import combine_outcomes

    first = _outcomes("same", ["big", "small"], 2)
    second = _outcomes("same", ["big"], 2).assign(tenant="second")
    third = _outcomes("same", ["unpriced"], 1).assign(tenant="third")
    _, report = combine_outcomes([pd.concat([first, second, third])])
    assert report["coverage_by_source"]["same"] == {
        "filtered_out": 1, "missing_models": 0, "pending_only": 0, "fully_graded": 4,
    }


def test_pool_coverage_counts_observed_categories_and_recovers_missing_sources():
    from tine.data import combine_outcomes

    rows = _outcomes("coding", ["big", "small"], 2)
    rows["tenant"] = rows.tenant.astype("category")
    rows["task_type"] = rows.task_type.astype("category")
    rows["source_task_type"] = pd.Categorical(["first", None, None, None], categories=["first", "unused"])
    _, report = combine_outcomes([rows], task_type="pooled")
    assert report["tasks_by_source"] == {"first": 1, "coding": 1}
    assert {name: counts["fully_graded"] for name, counts in report["coverage_by_source"].items()} == {
        "first": 1, "coding": 1,
    }


def test_pooling_fills_missing_source_before_relabeling():
    from tine.data import combine_outcomes

    rows = _outcomes("mbpp", ["big", "small"], 2)
    rows["source_task_type"] = ["mbpp", None, None, "mbpp"]
    result, report = combine_outcomes([rows], task_type="coding")
    assert result.source_task_type.tolist() == ["mbpp"] * 4
    assert report["tasks_by_source"] == {"mbpp": 2}


def test_pooling_recovers_source_from_another_model_of_the_same_task():
    from tine.data import combine_outcomes

    rows = _outcomes("coding", ["big", "small"], 2)
    rows["source_task_type"] = ["humaneval", None, None, "mbpp"]
    result, report = combine_outcomes([rows], task_type="combined")
    assert result.source_task_type.tolist() == ["humaneval", "humaneval", "mbpp", "mbpp"]
    assert report["tasks_by_source"] == {"humaneval": 1, "mbpp": 1}


def test_pool_rejects_conflicting_fallback_sources_before_relabeling():
    from tine.data import combine_outcomes

    # Two models for the same task arrive in different files with no recorded source.
    first = _outcomes("a", ["big", "small"], 2).drop(index=1).assign(source_task_type=None)
    second = _outcomes("b", ["big", "small"], 2).drop(index=0).assign(source_task_type=None)
    second.loc[1, ["task_id", "prompt"]] = first.loc[0, ["task_id", "prompt"]]
    for frames in ([first, second], [second, first]):
        with pytest.raises(ValueError, match="Conflicting source_task_type"):
            combine_outcomes(frames, task_type="coding")


def test_source_recovery_does_not_cross_tenant_boundaries():
    from tine.data import combine_outcomes

    first = _outcomes("coding", ["big", "small"], 1)
    second = first.copy()
    first["tenant"], second["tenant"] = "a", "b"
    first["source_task_type"] = ["humaneval", None]
    second["source_task_type"] = [None, "mbpp"]
    result, report = combine_outcomes([first, second], task_type="combined")
    assert result.loc[result.tenant == "a", "source_task_type"].tolist() == ["humaneval"] * 2
    assert result.loc[result.tenant == "b", "source_task_type"].tolist() == ["mbpp"] * 2
    assert report["tasks_by_source"] == {"humaneval": 1, "mbpp": 1}


@pytest.mark.parametrize("label", ["NA", "null", "001"])
def test_pooled_source_names_survive_csv_reload(tmp_path, label):
    from tine.data import combine_outcomes

    pooled, _ = combine_outcomes([_outcomes(label, ["big", "small"], 2)], task_type="coding")
    path = tmp_path / "pooled.csv"
    write_outcomes(pooled, path)
    result, report = combine_outcomes([read_outcomes(path)], task_type="combined")
    assert result.source_task_type.tolist() == [label] * 4
    assert report["tasks_by_source"] == {label: 2}


@pytest.mark.parametrize("source", [["humaneval", "mbpp"], ["", ""], [123, 123]])
def test_pooling_rejects_ambiguous_source_labels(source):
    from tine.data import combine_outcomes

    rows = _outcomes("coding", ["big", "small"], 1)
    rows["source_task_type"] = source
    with pytest.raises(ValueError, match="source_task_type"):
        combine_outcomes([rows], task_type="combined")
