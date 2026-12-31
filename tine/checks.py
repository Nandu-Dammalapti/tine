"""Validate measured checks and simulated catch rates before escalation."""

import numpy as np
import pandas as pd

from tine.data import _success, _validate_csv_structure


def _read_check_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        _validate_csv_structure(stream)
        return pd.read_csv(stream, dtype=str, keep_default_na=False)


def read_checks(path):
    """Preserve literal task/model IDs and distinguish empty checks from failures."""
    return _read_check_csv(path)


def read_catch_rates(path) -> dict[str, float]:
    """Read simulated probabilities without inferring booleans or numeric model IDs."""
    frame = _read_check_csv(path)
    if not {"model", "catch_rate"} <= set(frame.columns):
        raise ValueError("expected model and catch_rate columns")
    if frame.empty or frame.model.str.strip().eq("").any() or frame.model.duplicated().any():
        raise ValueError("expected one row per nonempty model name")
    try:
        rates = frame.catch_rate.astype(float)
    except ValueError:
        raise ValueError("catch_rate must be numeric") from None
    if not rates.between(0, 1).all():
        raise ValueError("catch_rate must be between 0 and 1")
    return dict(zip(frame.model, rates, strict=True))


def _selected(checks, tasks, models):
    """Select rows for one tenant and preserve the requested model column order."""
    def require_ids(values, name):
        if not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError(f"{name} must contain nonempty text identifiers")

    if not isinstance(checks, pd.DataFrame) or not checks.columns.is_unique:
        raise ValueError("checks must be a table with unique columns")
    required = {"task_id", "model", "passed"}
    if required - set(checks.columns):
        raise ValueError("checks require task_id, model, and passed columns")
    if (not isinstance(tasks, pd.DataFrame) or not tasks.columns.is_unique
            or not {"tenant", "task_id"} <= set(tasks.columns)):
        raise ValueError("tasks require unique columns including tenant and task_id")
    # nunique() skips nulls. Never let the first row supply another task's tenant.
    require_ids(tasks.tenant, "tasks.tenant")
    require_ids(tasks.task_id, "tasks.task_id")
    if tasks.empty or tasks.tenant.nunique() != 1:
        raise ValueError("Check alignment requires one nonempty tenant task set")
    if not pd.api.types.is_list_like(models, allow_sets=False):
        raise ValueError("Check alignment requires an ordered collection of model names")
    # Use one snapshot for matching, pivot order and the per-model counts.
    models = list(models)
    if not models:
        raise ValueError("Check alignment requires at least one model name")
    require_ids(models, "Requested model names")
    if tasks.task_id.duplicated().any() or len(set(models)) != len(models):
        raise ValueError("Check alignment requires unique task IDs and model names")
    tenant = tasks.tenant.iloc[0]
    selected = checks.copy()
    scoped = "tenant" in selected
    for column in ["task_id", "model", *(["tenant"] if scoped else [])]:
        require_ids(selected[column], f"Check {column}")
    if scoped:
        selected = selected.loc[selected.tenant == tenant]
    selected = selected.loc[selected.task_id.isin(tasks.task_id) & selected.model.isin(models)]
    if selected.duplicated(["task_id", "model"]).any():
        raise ValueError("Duplicate check results for tenant/task_id/model; choose one check run explicitly")
    return selected, tenant, scoped, models


def _outcome(value, column: str):
    """True, False, or None for an empty or missing value."""
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if value in {"0.0", "1.0"}:
            value = float(value)
    try:
        return _success(value)
    except (TypeError, ValueError):
        raise ValueError(f"{column} must contain Boolean/zero-one check results or an empty unknown") from None


def _aligned_labels(selected, column, tasks, models):
    # Mapping a categorical Series also parses unused categories from unrelated rows.
    values = selected[column].astype(object).map(lambda value: _outcome(value, column))
    pivot = selected.assign(**{column: values}).pivot(index="task_id", columns="model", values=column)
    return pivot.reindex(index=tasks.task_id.to_numpy(), columns=models)


def prepare_checks(checks, tasks, models):
    """Return a tenant-scoped Boolean pass matrix and explicit evidence coverage.

    Missing/unknown results conservatively pass without evidence, as no check
    demonstrated a reason to escalate. Duplicate measurements require an
    explicit choice of run by the caller, rather than aggregation.
    """
    selected, tenant, scoped, models = _selected(checks, tasks, models)
    aligned = _aligned_labels(selected, "passed", tasks, models)
    known = aligned.notna().to_numpy()
    passes = np.where(known, aligned.to_numpy(), True).astype(bool)
    report = {
        "tenant": tenant, "identity_scope": "tenant/task/model" if scoped else "single-tenant task/model",
        "source_rows": len(checks), "matched_rows": len(selected),
        "ignored_rows": len(checks) - len(selected), "expected_checks": int(known.size),
        "known_checks": int(known.sum()), "unknown_checks": int((~known).sum()),
        "unknown_policy": "pass_without_evidence",
        "per_model": {model: {"known": int(known[:, column].sum()),
                              "expected": len(tasks)} for column, model in enumerate(models)},
    }
    return passes, report


def check_matches(checks, tasks, models):
    """Whether each candidate's answer equals the frontier's, where the checks say.

    Reads the optional ``matches_frontier`` column that ``scripts/agreement_pairs.py``
    writes beside ``passed``, for the same rows ``prepare_checks`` reads. Returns a
    matrix aligned like its pass matrix, holding True, False, or None where the
    checks do not say, or None when the checks have no such column.
    """
    selected, _, _, models = _selected(checks, tasks, models)
    if "matches_frontier" not in selected:
        return None
    aligned = _aligned_labels(selected, "matches_frontier", tasks, models)
    matches = np.empty(aligned.shape, dtype=object)
    for index, value in np.ndenumerate(aligned.to_numpy(dtype=object)):
        matches[index] = None if pd.isna(value) else bool(value)
    return matches
