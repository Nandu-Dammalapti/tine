import html
import importlib.util
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tine.ledger import Ledger
from tine.policy import DIGEST_FIELD, FREEZE_EDITED, FREEZE_UNCHANGED, policy_digest
from tine.report_page import NOT_KNOWN, count, headline, headline_sentences, money, percent, render
from tine.shadow import SHADOW_SCOPE, ShadowStore

spec = importlib.util.spec_from_file_location(
    "tine_savings_report", Path(__file__).parents[1] / "scripts" / "savings_report.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)

@pytest.mark.parametrize("source", ["ledger", "report-json", "policy"])
@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_report_output_cannot_replace_an_input(tmp_path, source, alias):
    ledger_path = tmp_path / "ledger.sqlite3"
    ledger = Ledger(ledger_path)
    ledger.record(tenant="acme", provider="openai", model="big", request_body={"q": "fixture"})
    ledger.close()
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"ledger_report": {"tenant": "acme"}}))
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({"version": 1, "tenant": "acme", "frontier": "big", "stages": []}))
    inputs = {"ledger": ledger_path, "report-json": report_path, "policy": policy_path}
    before = {name: path.read_bytes() for name, path in inputs.items()}
    output = inputs[source]
    if alias != "same":
        output = tmp_path / "report.html"
        if alias == "symlink":
            output.symlink_to(inputs[source])
        else:
            output.hardlink_to(inputs[source])
    arguments = ["--tenant", "acme", "--output", str(output)]
    if source == "policy":
        arguments += ["--report-json", str(report_path), "--policy", str(policy_path)]
    else:
        arguments += [f"--{source}", str(inputs[source])]
    with pytest.raises(SystemExit, match="Output must not overwrite"):
        cli.main(arguments)
    assert {name: path.read_bytes() for name, path in inputs.items()} == before


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_report_output_protects_sqlite_sidecars_before_reading_ledger(tmp_path, monkeypatch, suffix):
    ledger_path = tmp_path / "ledger.sqlite3"
    sidecar = tmp_path / f"ledger.sqlite3{suffix}"
    sidecar.write_bytes(b"existing SQLite support file")
    # Do not open deliberately fake SQLite files. Refusal must precede reading.
    monkeypatch.setattr(cli, "build", lambda **kwargs: "<html>fixture</html>")
    with pytest.raises(SystemExit, match="Output must not overwrite"):
        cli.main(["--ledger", str(ledger_path), "--tenant", "acme", "--output", str(sidecar)])
    assert sidecar.read_bytes() == b"existing SQLite support file"


HOSTILE = '<script>alert("x")</script><img src=x onerror=1>\'&'
POLICY = {
    "version": 1, "tenant": "acme", "task_type": "quiz", "frontier": "big",
    "stages": [{"models": ["small-a", "small-b"], "check": "agreement"},
               {"models": ["mid"], "check": "tests+judge:sonnet"}],
    "guarantee": {"epsilon": 0.02, "delta": 0.05, "certified": True, "bound": 0.0162, "certify_tasks": 1426,
                  "certify_degradation_rate": 0.0105, "statement": "With confidence 1 - delta, the loss is small."},
    "estimate": {"scope": "held-out test tasks", "test_tasks": 1414, "savings": 0.525},
}


def filled_ledger() -> Ledger:
    """Three routed requests: two confirmed with every cost, one still pending."""
    ledger = Ledger()
    for cost, routing, baseline in ((0.25, 0.05, 1.0), (0.5, 0.2, 1.0)):
        ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": cost}, success=True,
                      cost_usd=cost, routing_cost_usd=routing, baseline_cost_usd=baseline)
    ledger.record(tenant="acme", provider="openai", model="big", request_body={"q": "pending"}, cost_usd=1.0)
    return ledger


def routed_ledger() -> Ledger:
    """Live routing through a policy, as the proxy records it with the baseline estimate
    on: three answers from a cheaper model with an estimated baseline, one more whose
    routing cost is not known, one with no baseline at all, one request that escalated
    to the frontier (its baseline measured), one failure and one pending."""
    ledger = Ledger()
    for index in range(3):
        ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": index}, success=True,
                      cost_usd=0.1, routing_cost_usd=0.05, baseline_cost_usd=1.0, baseline_estimated=True)
    ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": "unpriced"}, success=True,
                  cost_usd=0.1, routing_cost_usd=None, baseline_cost_usd=1.0, baseline_estimated=True)
    ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": "no baseline"}, success=True,
                  cost_usd=0.1, routing_cost_usd=0.05)
    ledger.record(tenant="acme", provider="openai", model="big", request_body={"q": "hard"}, success=True,
                  cost_usd=1.0, routing_cost_usd=0.15, baseline_cost_usd=1.0)
    ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": "wrong"}, success=False,
                  cost_usd=0.1, routing_cost_usd=0.0, baseline_cost_usd=1.0, baseline_estimated=True)
    ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": "later"}, cost_usd=0.1,
                  routing_cost_usd=0.05)
    return ledger


def add_shadow_rows(ledger: Ledger) -> ShadowStore:
    """Four shadowed requests: two accepted and matching, one accepted by a code check
    (not compared), one not accepted. The last has an unknown shadow cost."""
    store = ShadowStore(ledger)
    call = {"model": "small-a", "cost_usd": 0.1, "error": None}
    accepted = {"accepted": True, "stage": 0, "served_by": "small-a", "answer": "B", "calls": [call]}
    runs = [("s1", accepted, "B"), ("s2", accepted, "C"),
            ("s3", {**accepted, "comparable": False}, "anything"),
            ("s4", {"accepted": False, "stage": None, "served_by": None, "answer": None,
                    "calls": [{"model": "small-a", "cost_usd": None, "error": "timeout"}]}, "B")]
    for request_id, outcome, frontier_answer in runs:
        store.record(request_id=request_id, tenant="acme", provider="openai", policy=POLICY, outcome=outcome,
                     frontier_answer=frontier_answer, frontier_cost_usd=1.0)
    return store


def text_of(page: str) -> str:
    """The page as a reader sees it: tags and the style block removed, entities decoded."""
    body = re.sub(r"<style>.*?</style>", "", page, flags=re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", body)).split())


def poisoned(value):
    """The same structure with every leaf replaced by a hostile string."""
    if isinstance(value, dict):
        return {key: poisoned(item) for key, item in value.items()}
    if isinstance(value, list):
        return [poisoned(item) for item in value]
    return HOSTILE


def test_money_is_readable_for_tiny_and_large_amounts():
    assert money(0.000127) == "$0.000127" and money(0.0127) == "$0.0127"
    assert money(0.69812) == "$0.698" and money(0.25) == "$0.25" and money(0.3) == "$0.30"
    assert money(0.9999) == "$1.00" and money(1) == "$1.00" and money(1234567.891) == "$1,234,567.89"
    assert money(-0.15) == "-$0.15" and money(0) == "$0.00" and money(0.0) == "$0.00"
    assert money(1e-9) == "under $0.000001" and money(-1e-9) == "above -$0.000001"


def test_unknown_values_are_never_shown_as_zero():
    for unknown in (None, float("nan"), float("inf"), True, "12", HOSTILE, [1]):
        assert money(unknown) == NOT_KNOWN and percent(unknown) == NOT_KNOWN and count(unknown) == NOT_KNOWN
    assert count(1.5) == NOT_KNOWN and count(1414) == "1,414" and percent(0.5346) == "53.5%"
    assert percent(-0.00001) == "0.0%"
    # JSON allows an integer of any length. It must not crash the page.
    for huge in (10**400, -(10**400)):
        assert money(huge) == NOT_KNOWN and percent(huge) == NOT_KNOWN and count(huge) == NOT_KNOWN
    assert percent(1e300) == NOT_KNOWN


def test_percentages_are_never_rounded_in_the_policys_favour():
    # A saving or a share is rounded down, a loss bound up.
    assert percent(0.5346324414140835, rounding="down") == "53.4%"
    assert percent(0.016151136041472752, rounding="up", digits=2) == "1.62%"
    assert percent(-0.2005, rounding="down") == "-20.1%"  # a loss is not rounded towards zero
    assert percent(0.02, rounding="up", digits=2) == "2.00%" and percent(0.5, rounding="down") == "50.0%"
    # Float noise does not cost a whole step: 1 - 0.1 style results stay where they belong.
    assert percent(0.8999999999999999, rounding="down") == "90.0%"
    assert percent(0.020000000000000004, rounding="up", digits=2) == "2.00%"
    assert percent(-0.00000001, rounding="down") == "-0.1%" and percent(0.0, rounding="down") == "0.0%"
    # The figures of the recorded replay (results/2026-11-16-shadow-replay), as a report holds them.
    replay = {"shadowed_requests": 1414, "policy_would_accept": 1099, "policy_would_accept_share": 1099 / 1414,
              "accepted_matching_frontier": 1041, "accepted_matching_frontier_share": 1041 / 1099,
              "cost_known_requests": 1414, "unknown_cost_requests": 0, "frontier_cost_usd": 0.69812,
              "projected_policy_cost_usd": 0.3248824, "projected_savings_usd": 0.69812 - 0.3248824,
              "projected_savings_fraction": 1 - 0.3248824 / 0.69812}
    assert headline(None, replay) == (
        "Of 1,414 shadowed requests, the policy would have answered 77.7% with cheaper models; its projected cost "
        "is $0.325 against the frontier model's $0.698: a projected saving of $0.373 (53.4%).")
    text = text_of(render(None, replay, tenant="benchmark", generated_at="now",
                          policy={**POLICY, "guarantee": {**POLICY["guarantee"], "bound": 0.016151136041472752,
                                                          "certify_degradation_rate": 0.010518934081346423},
                                  "estimate": {"test_tasks": 1414, "savings": 0.5251849252277546}}))
    assert "same answer as the frontier model 94.7% (1,041 answers)" in text
    assert "Upper bound on the loss, from the certify tasks 1.62%" in text
    assert "Loss observed on those tasks 1.06%" in text and "held-out test tasks was 52.5%" in text
    assert "Savings and shares are rounded down" not in text and "rounded down" in text


def test_headline_says_so_when_there_is_nothing_to_report():
    empty_ledger, empty_shadow = Ledger().report("acme"), ShadowStore(Ledger()).report("acme")
    for ledger_report, shadow_report in ((None, None), (empty_ledger, empty_shadow), ({}, {})):
        sentence = headline(ledger_report, shadow_report)
        assert sentence.startswith("Nothing has been measured yet") and "$" not in sentence and "%" not in sentence
    page = text_of(render(empty_ledger, empty_shadow, tenant="acme", generated_at="now"))
    assert "No request has been shadowed" in page and "Ledger: requests" not in page and "$" not in page
    # A count that cannot be read is not the same as a count of zero.
    unread = text_of(render(None, {"shadowed_requests": None}, tenant="acme", generated_at="now"))
    assert "The number of shadowed requests is not known" in unread and "No request has been shadowed" not in unread


def test_headline_for_shadow_only_leads_with_what_was_shadowed():
    ledger = Ledger()
    report = add_shadow_rows(ledger).report("acme")
    sentence = headline(ledger.report("acme"), report)
    assert sentence.startswith("Of 4 shadowed requests, the policy would have answered 75.0% with cheaper models")
    assert "on the 3 requests whose costs are all known" in sentence
    assert "projected cost is $0.30 against the frontier model's $3.00" in sentence
    assert sentence.endswith("a projected saving of $2.70 (90.0%).")


def test_headline_does_not_project_a_saving_from_unknown_costs():
    report = {"shadowed_requests": 10, "policy_would_accept": 4, "policy_would_accept_share": 0.4,
              "frontier_cost_usd": None, "projected_policy_cost_usd": None, "projected_savings_usd": None}
    sentence = headline(None, report)
    assert sentence == ("Of 10 shadowed requests, the policy would have answered 40.0% with cheaper models; "
                        "their costs are not known, so no saving is projected.")


def test_headline_for_live_routing_leads_with_the_measured_ledger():
    ledger = filled_ledger()
    sentence = headline(ledger.report("acme"), add_shadow_rows(ledger).report("acme"))
    # The saving is a subtotal, so the sentence says how many recorded requests it covers.
    assert sentence == ("On 2 of 3 recorded requests, those with a confirmed successful outcome and known costs, "
                        "answers and routing together cost $1.00 against a baseline of $2.00: "
                        "a net saving of $1.00 (50.0%).")
    whole = Ledger()
    whole.record(tenant="acme", provider="openai", model="m", request_body={}, success=True, cost_usd=0.25,
                 routing_cost_usd=0.05, baseline_cost_usd=1.0)
    assert headline(whole.report("acme"), None).startswith(
        "On 1 request with a confirmed successful outcome and known costs, answers")


def test_a_saving_on_escalated_requests_only_shows_what_it_leaves_out():
    """With no baseline estimate, only escalated requests are comparable, and they cost
    more than the baseline. The page must show how many successes are left out."""
    ledger = Ledger()
    for index in range(3):  # answered by a cheaper model: the frontier baseline was not observed
        ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": index}, success=True,
                      cost_usd=0.1, routing_cost_usd=0.05)
    ledger.record(tenant="acme", provider="openai", model="big", request_body={"q": "hard"}, success=True,
                  cost_usd=1.0, routing_cost_usd=0.15, baseline_cost_usd=1.0)
    report = ledger.report("acme")
    assert headline_sentences(report, None) == [
        "The measured saving covers only 1 of 4 confirmed successful requests, those whose frontier cost was "
        "measured.",
        "On them, answers and routing together cost $1.15 against a baseline of $1.00: $0.15 more than the "
        "baseline, so there is no net saving.",
        "If the proxy routes through a policy, the frontier model's cost is measured only for requests that "
        "escalated to it; the requests cheaper models answered are then the ones left out, and this figure is not "
        "the policy's saving.",
        "No estimated or projected figure is available for the requests left out: set the proxy to estimate the "
        "baseline, or run shadow mode."]
    page = render(report, None, tenant="acme", generated_at="now")
    # The title line states the scope, not the loss.
    assert "<h1>The measured saving covers only 1 of 4 confirmed successful requests" in page
    assert "$" not in page[page.index("<h1>"):page.index("</h1>")]
    text = text_of(page)
    assert "Confirmed successful but in none of these figures, because a cost or the baseline is not known 3" in text
    assert "The measured saving covers 1 of 4 confirmed successes." in text
    unknown = text_of(render({**report, "verified_successes": None}, None, tenant="acme", generated_at="now"))
    assert "because a cost or the baseline is not known not known" in unknown
    assert "The measured saving covers only" not in unknown  # nothing is claimed about a count not known


def test_a_baseline_the_caller_supplied_is_shown_apart_and_never_promised_in_the_measured_saving():
    """The ledger counts only proxy-measured baselines as measured. The page must show
    where a caller's baseline went, not count it as left out, and not tell the reader
    that supplying one brings a request into the measured saving."""
    ledger = Ledger()
    ledger.record(tenant="acme", provider="openai", model="big", request_body={"q": "hard"}, success=True,
                  cost_usd=1.0, routing_cost_usd=0.1, baseline_cost_usd=1.0)
    ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": 1}, success=True,
                  cost_usd=0.1, routing_cost_usd=0.1, baseline_cost_usd=0.5, baseline_estimated=True)
    supplied = ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": 2},
                             cost_usd=0.1, routing_cost_usd=0.1)
    ledger.update_outcome("acme", supplied, True, baseline_cost_usd=1.0)
    report = ledger.report("acme")
    assert (report["comparable_verified_requests"], report["caller_baseline_requests"]) == (1, 1)
    sentences = headline_sentences(report, None)
    assert "Supplied by the caller, not measured: on 1 confirmed successful request whose frontier cost the caller " \
           "supplied through the outcome endpoint, the result is a saving of $0.80." in sentences
    text = text_of(render(report, None, tenant="acme", generated_at="now"))
    for expected in (
        "Estimated or caller-supplied, not measured Confirmed successful, with the frontier model's cost estimated 1",
        "Confirmed successful, with the frontier model's cost supplied by the caller 1",
        "Net saving on those, from the caller's baseline $0.80 (the caller's figure, not measured)",
        "Confirmed successful but in none of these figures, because a cost or the baseline is not known 0",
        "the request never counts in the measured saving. A baseline the caller supplies later",
        "The caller cannot replace a baseline the proxy measured",
    ):
        assert expected in text, expected
    for stale in ("unless a baseline is supplied", "only if a measured baseline was supplied later",
                  "supply measured baselines", "Outcomes and baseline costs are reported by the caller",
                  "Without supplied baselines"):
        assert stale not in text, stale
    # A report from before baseline sources has no caller count: none are shown apart.
    old = {key: value for key, value in report.items() if not key.startswith("caller_baseline")}
    old_text = text_of(render(old, None, tenant="acme", generated_at="now"))
    assert "supplied by the caller 1" not in old_text and "Estimated, not measured Confirmed" in old_text
    assert "because a cost or the baseline is not known 1" in old_text


def test_live_routing_keeps_estimated_baselines_out_of_the_measured_saving():
    """With live routing, the measured saving covers only the escalated request. The
    headline must say so and point to the estimated and projected figures, each
    labelled as what it is, and the estimated saving must never join the measured one."""
    ledger = routed_ledger()
    report = ledger.report("acme")
    assert (report["comparable_verified_requests"], report["estimated_baseline_requests"]) == (1, 3)
    shadow = add_shadow_rows(ledger).report("acme")
    assert headline_sentences(report, shadow) == [
        "The measured saving covers only 1 of 6 confirmed successful requests, those whose frontier cost was "
        "measured.",
        "On them, answers and routing together cost $1.15 against a baseline of $1.00: $0.15 more than the "
        "baseline, so there is no net saving.",
        "Under live routing the frontier model's cost is measured only for requests that escalated to it, so this "
        "figure leaves out the requests cheaper models answered and is not the policy's saving.",
        "Estimated, not measured: on 3 confirmed successful requests that cheaper models answered, with the "
        "frontier model's cost estimated from each answer's token counts, the result is an estimated saving of "
        "$2.55.",
        "Projected, not measured: on 3 shadowed requests with all costs known, shadow mode puts the policy at a "
        "projected saving of $2.70 (90.0%)."]
    page = render(report, shadow, tenant="acme", generated_at="now")
    title = page[page.index("<h1>"):page.index("</h1>")]
    assert "$" not in title and "covers only 1 of 6" in title
    assert page.index("</h1>") < page.index('class="lead"') < page.index("</header>")
    text = text_of(page)
    for expected in (
        "Requests recorded 8", "Confirmed successful 6", "Confirmed failed 1", "Outcome still pending 1",
        "Requests with a cost that is not known 1 (answer cost missing on 0, routing cost missing on 1)",
        "Requests the measured saving is computed on 1",
        "Baseline: the frontier model's measured cost $1.00",
        "Net saving, measured -$0.15 (-15.0%)",
        "Estimated, not measured Confirmed successful, with the frontier model's cost estimated 3",
        "Net saving on those, estimated $2.55 (estimated, not measured)",
        "Confirmed successful but in none of these figures, because a cost or the baseline is not known 2",
        "Known answer spend, all recorded requests $1.70",
        "Known routing spend, all recorded requests $0.40",
        "Known spend, answers and routing together $2.10",
        "Known spend per confirmed success not known",
        "The measured saving covers 1 of 6 confirmed successes.",
        "On the requests the measured saving covers, routing cost more than the baseline.",
        report["estimated_baseline_scope"],
    ):
        assert expected in text, expected
    assert "$2.55" not in text[text.index("Measured against the frontier model"):text.index("Estimated, not measured C")]


def test_estimated_figure_is_named_when_nothing_is_measured():
    ledger = Ledger()
    for index in range(2):
        ledger.record(tenant="acme", provider="openai", model="small-a", request_body={"q": index}, success=True,
                      cost_usd=0.1, routing_cost_usd=0.05, baseline_cost_usd=1.0, baseline_estimated=True)
    report = ledger.report("acme")
    assert headline_sentences(report, None) == [
        "Of 2 recorded requests, none is a confirmed success with known costs and a measured frontier cost, so no "
        "measured saving can be stated yet.",
        "Estimated, not measured: on 2 confirmed successful requests that cheaper models answered, with the "
        "frontier model's cost estimated from each answer's token counts, the result is an estimated saving of "
        "$1.70."]
    text = text_of(render(report, None, tenant="acme", generated_at="now"))
    assert "Net saving, measured not known" in text and "Net saving on those, estimated $1.70 (estimated" in text
    # With a shadow projection the projection leads, and the estimate follows it, labelled.
    shadow = add_shadow_rows(ledger).report("acme")
    sentences = headline_sentences(report, shadow)
    assert sentences[0].startswith("Of 4 shadowed requests") and sentences[1].startswith("Estimated, not measured")
    # An estimate that costs more is called what it is; one that is not known says so.
    loss = {**report, "estimated_baseline_savings_usd": -0.2}
    assert headline(loss, None).endswith(
        "the result is $0.20 more than the estimated baseline, so there is no estimated saving.")
    unknown = {**report, "estimated_baseline_savings_usd": None}
    assert headline(unknown, None).endswith("token counts, the estimated saving is not known.")
    assert "Net saving on those, estimated not known" in text_of(render(unknown, None, tenant="acme",
                                                                        generated_at="now"))


def test_shadow_sampling_state_is_shown_only_when_the_report_has_it():
    report = {**add_shadow_rows(Ledger()).report("acme"), "sampling": "stopped: the spending cap is reached"}
    assert "Shadow sampling when the report was read stopped: the spending cap is reached" in text_of(
        render(None, report, tenant="acme", generated_at="now"))
    assert "Shadow sampling when the report was read not known" in text_of(
        render(None, {**report, "sampling": None}, tenant="acme", generated_at="now"))
    report.pop("sampling")
    assert "Shadow sampling" not in render(None, report, tenant="acme", generated_at="now")
    # Shadow spend with every cost known is shown as it is, without "at least".
    known = {**report, "unknown_cost_shadow_calls": 0}
    assert "on calls with a known cost $0.30 Shadow calls and checks whose cost is not known 0" in text_of(
        render(None, known, tenant="acme", generated_at="now"))


def test_headline_calls_a_loss_a_loss():
    ledger = Ledger()
    ledger.record(tenant="acme", provider="openai", model="m", request_body={}, success=True, cost_usd=0.25,
                  routing_cost_usd=0.9, baseline_cost_usd=1.0)
    sentence = headline(ledger.report("acme"), None)
    assert sentence.endswith("$0.15 more than the baseline, so there is no net saving.")
    assert "On these requests, routing cost more than the baseline" in render(ledger.report("acme"), None, tenant="acme", generated_at="now")
    shadow = {"shadowed_requests": 2, "policy_would_accept": 0, "policy_would_accept_share": 0.0,
              "unknown_cost_requests": 0, "cost_known_requests": 2, "frontier_cost_usd": 1.0,
              "projected_policy_cost_usd": 1.2, "projected_savings_usd": -0.2, "projected_savings_fraction": -0.2}
    assert headline(None, shadow).endswith("$0.20 more than the frontier model, so there is no projected saving.")


def test_a_ledger_with_only_pending_requests_states_no_saving():
    ledger = Ledger()
    ledger.record(tenant="acme", provider="openai", model="big", request_body={}, cost_usd=1.0)
    report = ledger.report("acme")
    assert headline(report, None).startswith("Of 1 recorded request, none has a confirmed successful outcome")
    page = text_of(render(report, None, tenant="acme", generated_at="now"))
    assert "Net saving, measured not known" in page and "Until one does, no measured saving is stated." in page
    assert "Outcome still pending 1" in page and "Net saving, measured $" not in page


def test_round_trip_from_a_ledger_with_shadow_rows_to_the_page():
    ledger = filled_ledger()
    shadow_report = add_shadow_rows(ledger).report("acme")
    when = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
    page = render(ledger.report("acme"), shadow_report, tenant="acme", generated_at=when, policy=POLICY)
    text = text_of(page)
    for expected in (
        "Tenant acme . Generated 2026-11-16T12:00:00+00:00.",
        "Requests shadowed 4",
        "Policy would have answered with cheaper models 3 (75.0%)",
        "Of those, same answer as the frontier model 50.0% (1 of 2 compared)",
        "Accepted by a code check, not compared 1",
        "Requests with all costs known 3",
        "Requests left out because a cost is not known 1",
        "Frontier model cost, on requests with known costs $3.00",
        "Projected policy cost, on the same requests $0.30",
        "Projected saving $2.70 (90.0%)",
        "What shadow mode itself cost, on calls with a known cost at least $0.30 (1 call or check of unknown "
        "cost not included)",
        "Shadow calls and checks whose cost is not known 1",
        "Shadow calls made 4",
        "Shadow calls that failed 1",
        "Requests recorded 3",
        "Confirmed successful 2",
        "Outcome still pending 1",
        "Requests with a cost that is not known 1 (answer cost missing on 0, routing cost missing on 1)",
        "Verified answer cost $0.75",
        "Routing cost (second opinions, escalated attempts, checks) $0.25",
        "Requests the measured saving is computed on 2",
        "Baseline: the frontier model's measured cost $2.00",
        "Net saving, measured $1.00 (50.0%)",
        "Confirmed successful, with the frontier model's cost estimated 0",
        "Net saving on those, estimated no such requests",
        "Confirmed successful but in none of these figures, because a cost or the baseline is not known 0",
        "Known answer spend, all recorded requests $1.75",
        "Known routing spend, all recorded requests $0.25",
        "Known spend, answers and routing together $2.00",
        "Known spend per confirmed success not known",
    ):
        assert expected in text, expected
    # Sections come in the promised order, after the headline.
    order = [page.index(mark) for mark in ("<h1>", "Shadow mode: what", "Ledger: requests", "The policy in plain",
                                           "What this does and does not show")]
    assert order == sorted(order)


def test_policy_is_described_in_plain_words():
    text = text_of(render(None, None, tenant="acme", generated_at="now", policy=POLICY))
    assert "Ask small-a and small-b . Accept the answer only if all 2 give the same one." in text
    assert "Ask mid . Accept the answer only if the check named tests+judge:sonnet passes." in text
    assert "If no stage accepted an answer, send the request to big ." in text
    assert "Quality limit 2.0% (epsilon = 0.02)" in text and "Confidence 95.0% (delta = 0.05)" in text
    assert "Upper bound on the loss, from the certify tasks 1.62% " in text
    assert "Loss observed on those tasks 1.05% " in text
    assert "This describes the policy file supplied when the page was made." in text
    # The bound is an upper limit, so it is rounded up: 1.611% must not print as 1.61%.
    tight = {**POLICY, "guarantee": {**POLICY["guarantee"], "bound": 0.016111}}
    assert "from the certify tasks 1.62% " in text_of(render(None, None, tenant="acme", generated_at="now", policy=tight))
    assert "Graded tasks the bound rests on 1,426" in text and "Certified at this limit yes" in text
    empty = text_of(render(None, None, tenant="acme", generated_at="now",
                           policy={"version": 1, "frontier": "big", "stages": [], "guarantee": {"certified": False}}))
    assert "Every request goes to big ." in empty and "Certified at this limit no" in empty
    assert "Quality limit not known" in empty


def test_the_page_names_the_tenant_as_the_file_does_and_says_how_answers_are_read():
    text = text_of(render(None, None, tenant="acme", generated_at="now", policy=POLICY))
    assert "Tenant named in the policy file: acme ." in text and "frozen for: acme" not in text
    assert "The policy file names no pattern for reading answers" in text
    read = text_of(render(None, None, tenant="acme", generated_at="now",
                          policy={**POLICY, "answer_pattern": "Answer: ([A-D])"}))
    assert "Agreement compares the answer the pattern Answer: ([A-D]) reads from each reply." in read
    assert "The policy file is not signed." in text


def test_a_policy_edited_after_freezing_is_not_shown_as_certified():
    frozen = {**POLICY, "provenance": {"seed": 42}}
    frozen["provenance"][DIGEST_FIELD] = policy_digest(frozen)
    text = text_of(render(None, None, tenant="acme", generated_at="now", policy=frozen))
    assert f"Policy file {FREEZE_UNCHANGED}" in text and "Certified at this limit yes" in text
    relabelled = {**frozen, "tenant": "someone-else"}
    page = render(None, None, tenant="acme", generated_at="now", policy=relabelled)
    text = text_of(page)
    assert "Certified at this limit yes" not in text
    assert "Certified at this limit not confirmed: the file was edited after freezing" in text
    assert f"Policy file {FREEZE_EDITED}" in text and '<p class="warn">This policy file was edited' in page
    # A file from before digests is not called edited.
    for path in sorted((Path(__file__).parents[1] / "results").glob("*/policy-*.json")):
        shipped = json.loads(path.read_text(encoding="utf-8"))
        text = text_of(render(None, None, tenant="benchmark", generated_at="now", policy=shipped))
        assert "Policy file no digest (frozen before digests)" in text and "Certified at this limit yes" in text


def test_requests_sent_to_the_frontier_for_tools_are_counted_on_the_page():
    ledger = Ledger()
    store = add_shadow_rows(ledger)
    shadow = {**store.report("acme"), "sent_to_frontier_for_tools": 2}
    text = text_of(render(None, shadow, tenant="acme", generated_at="now"))
    assert "Sent to the frontier model untried, because the request defined tools 2" in text
    assert "untried" not in text_of(render(None, store.report("acme"), tenant="acme", generated_at="now"))


def test_every_caveat_from_the_scope_texts_is_carried():
    ledger = filled_ledger()
    ledger_report, shadow_report = ledger.report("acme"), add_shadow_rows(ledger).report("acme")
    text = text_of(render(ledger_report, shadow_report, tenant="acme", generated_at="now", policy=POLICY))
    for scope in (SHADOW_SCOPE, ledger_report["scope"], ledger_report["cost_scope"], ledger_report["savings_scope"],
                  ledger_report["estimated_baseline_scope"], POLICY["estimate"]["scope"]):
        assert scope in text
    for caveat in ("Equal answers are not correctness.", "They cover only requests whose costs are all known.",
                   "not a billing amount", "The measured saving uses measured baselines only.",
                   "shown on its own row as estimated, not measured",
                   "Under live routing the measured saving leans to the hardest requests.", "Shadow mode is not free.",
                   "A missing cost or outcome is never counted as zero.", "Only some requests are shadowed.",
                   "The figures describe the shadowed requests, not all traffic.", "rounded down"):
        assert caveat in text
    assert text.index("What this does and does not show") < text.index("Equal answers are not correctness.")
    assert "The baseline may be an estimate" not in text and "does not say how many baselines" not in text


def test_code_stages_are_shown_as_not_compared():
    report = {"shadowed_requests": 3, "policy_would_accept": 2, "policy_would_accept_share": 2 / 3,
              "accepted_compared_with_frontier": 0, "accepted_matching_frontier": 0,
              "accepted_matching_frontier_share": None}
    text = text_of(render(None, report, tenant="acme", generated_at="now"))
    assert "Of those, same answer as the frontier model not compared" in text
    assert "Accepted by a code check, not compared 2" in text


def test_nulls_and_missing_keys_render_as_not_known_never_zero():
    shadow = {"shadowed_requests": 5, "policy_would_accept": 2, "policy_would_accept_share": 0.4}
    ledger = {"requests": 5}
    text = text_of(render(ledger, shadow, tenant="acme", generated_at="now"))
    for line in ("Frontier model cost, on requests with known costs not known", "Projected saving not known",
                 "What shadow mode itself cost, on calls with a known cost not known", "Shadow calls made not known",
                 "Of those, same answer as the frontier model not known", "Net saving, measured not known",
                 "Verified answer cost not known", "Outcome still pending not known",
                 "Requests with a cost that is not known not known",
                 "Shadow calls and checks whose cost is not known not known",
                 "Confirmed successful, with the frontier model's cost estimated not known",
                 "Net saving on those, estimated not known", "Known spend per confirmed success not known",
                 "Known answer spend, all recorded requests not known",
                 "This ledger report does not say how many baselines were estimated."):
        assert line in text, line
    assert "$" not in text and " 0 " not in text and not re.search(r"(?<![\d.])0\.0%", text)
    nulled = dict.fromkeys(Ledger().report("acme"), None) | {"requests": 1}
    assert "$" not in text_of(render(nulled, dict.fromkeys(shadow, None), tenant="acme", generated_at="now"))


def test_shadow_spend_is_labelled_as_covering_known_costs_only():
    """ShadowStore.report sums the calls with a known cost, so it gives 0 when no call
    has one. The page must not present that as shadow mode having cost nothing."""
    store = ShadowStore(Ledger())
    unpriced = {"accepted": True, "stage": 0, "served_by": "small-a", "answer": "B",
                "calls": [{"model": "small-a", "cost_usd": None, "error": None}]}
    store.record(request_id="s1", tenant="acme", provider="openai", policy=POLICY, outcome=unpriced,
                 frontier_answer="B", frontier_cost_usd=1.0)
    report = store.report("acme")
    assert report["shadow_spend_usd"] == 0.0 and report["cost_known_requests"] == 0
    text = text_of(render(None, report, tenant="acme", generated_at="now"))
    assert ("What shadow mode itself cost, on calls with a known cost at least $0.00 (1 call or check of unknown "
            "cost not included)") in text
    assert "Shadow calls and checks whose cost is not known 1" in text
    assert "It sums only calls whose cost is known, so it is too low, and can read as zero" in text
    assert headline(None, report) == ("Of 1 shadowed request, the policy would have answered 100.0% with cheaper "
                                      "models; their costs are not known, so no saving is projected.")


def test_headline_reads_well_when_a_count_is_missing():
    shadow = {"shadowed_requests": 2, "frontier_cost_usd": 1.0, "projected_policy_cost_usd": 0.5,
              "projected_savings_usd": 0.5}
    assert headline(None, shadow) == (
        "Of 2 shadowed requests, the policy would have answered a share that is not known with cheaper models; "
        "its projected cost is $0.50 against the frontier model's $1.00 on the requests whose costs are all "
        "known: a projected saving of $0.50.")


def test_note_is_shown_under_the_headline_and_escaped():
    page = render(None, None, tenant="acme", generated_at="now", note="A replay of benchmark answers. " + HOSTILE)
    assert 'class="note"' in page and "A replay of benchmark answers." in page and HOSTILE not in page
    assert page.index("</h1>") < page.index('class="note"') < page.index("</header>")
    for absent in (None, "", "   ", 5):
        assert 'class="note"' not in render(None, None, tenant="acme", generated_at="now", note=absent)


def test_hostile_strings_in_every_data_field_are_escaped():
    ledger = filled_ledger()
    ledger_report = ledger.report("acme")
    shadow_report = {**add_shadow_rows(ledger).report("acme"), "sampling": "on"}
    pages = [render(poisoned(ledger_report), poisoned(shadow_report), tenant=HOSTILE, generated_at=HOSTILE,
                    policy=poisoned(POLICY), note=HOSTILE)]
    # One field at a time, so a field that is only reached when the rest is well formed is covered too. The
    # routed ledger reaches the estimated-baseline and partial-measurement wording.
    for full in (ledger_report, routed_ledger().report("acme")):
        assert {"estimated_baseline_requests", "estimated_baseline_savings_usd", "estimated_baseline_scope",
                "known_cost_per_verified_success_usd"} <= set(full)
        for name, report in (("ledger", full), ("shadow", shadow_report)):
            for key in report:
                reports = {"ledger": full, "shadow": shadow_report} | {name: {**report, key: HOSTILE}}
                pages.append(render(reports["ledger"], reports["shadow"], tenant="acme", generated_at="now",
                                    policy=POLICY))
    assert "unknown_cost_shadow_calls" in shadow_report
    for key in ("estimated_baseline_scope", "sampling"):
        page = render(routed_ledger().report("acme") | {key: HOSTILE}, shadow_report | {key: HOSTILE},
                      tenant="acme", generated_at="now")
        assert html.escape(HOSTILE) in page
        pages.append(page)
    for path in (("tenant",), ("task_type",), ("frontier",), ("stages", 0, "models", 0), ("stages", 1, "check"),
                 ("guarantee", "epsilon"), ("guarantee", "delta"), ("guarantee", "bound"),
                 ("guarantee", "certify_tasks"), ("guarantee", "statement"), ("guarantee", "certified"),
                 ("estimate", "scope"), ("estimate", "savings"), ("estimate", "test_tasks")):
        policy = json.loads(json.dumps(POLICY))
        target = policy
        for step in path[:-1]:
            target = target[step]
        target[path[-1]] = HOSTILE
        pages.append(render(ledger_report, shadow_report, tenant="acme", generated_at="now", policy=policy))
    for page in pages:
        assert "<script" not in page.lower() and "<img" not in page.lower() and "onerror=1>" not in page
        assert HOSTILE not in page
    assert html.escape(HOSTILE) in pages[0]
    assert pages[0].count(html.escape(HOSTILE)) >= 15  # tenant (twice), time, note, sampling, scopes, policy names


def test_page_is_self_contained():
    ledger = filled_ledger()
    page = render(ledger.report("acme"), add_shadow_rows(ledger).report("acme"), tenant="acme",
                  generated_at="now", policy=POLICY)
    lowered = page.lower()
    for forbidden in ("http", "<script", "<link", "<img", "<iframe", "<object", "<embed", "<form", "@import",
                      "url(", " src=", " href=", "javascript:", " onload", " onclick"):
        assert forbidden not in lowered, forbidden
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")
    assert "prefers-color-scheme:dark" in page and 'name="viewport"' in page
    assert page.count("<style>") == 1 and "<title>Savings report: acme</title>" in page


def test_cost_bars_are_scaled_and_dropped_when_a_cost_is_unknown():
    shadow = {"shadowed_requests": 1, "frontier_cost_usd": 2.0, "projected_policy_cost_usd": 0.5}
    page = render(None, shadow, tenant="acme", generated_at="now")
    assert 'style="width:100.0%"' in page and 'style="width:25.0%"' in page
    assert 'class="bars"' not in render(None, {**shadow, "projected_policy_cost_usd": None}, tenant="acme",
                                        generated_at="now")
    assert 'class="bars"' not in render(None, {**shadow, "frontier_cost_usd": HOSTILE}, tenant="acme",
                                        generated_at="now")


def test_cli_reads_a_ledger_file_read_only_and_writes_the_page(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    ledger = Ledger(path)
    ledger.record(tenant="acme", provider="openai", model="small-a", request_body={}, success=True, cost_usd=0.25,
                  routing_cost_usd=0.05, baseline_cost_usd=1.0)
    ledger.record(tenant="other", provider="openai", model="big", request_body={}, success=True, cost_usd=9.0,
                  routing_cost_usd=0.0, baseline_cost_usd=9.0)
    add_shadow_rows(ledger)
    ledger.close()
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(POLICY), encoding="utf-8")
    before = path.read_bytes()
    output = tmp_path / "out" / "report.html"
    cli.main(["--ledger", str(path), "--tenant", "acme", "--policy", str(policy_path), "--output", str(output),
              "--generated-at", "2026-11-16"])
    text = text_of(output.read_text(encoding="utf-8"))
    assert "a net saving of $0.70 (70.0%)" in text and "Requests shadowed 4" in text
    assert "Generated 2026-11-16." in text and "The policy in plain words" in text
    assert "$9.00" not in text  # the other tenant's requests stay out
    assert "Note." not in text  # the policy given is the one the shadow rows were run with
    assert path.read_bytes() == before
    with pytest.raises(Exception):
        cli.open_read_only(path)._db.execute("DELETE FROM requests")


def test_cli_says_so_when_shadow_rows_were_run_with_another_policy(tmp_path, capsys):
    path = tmp_path / "ledger.sqlite3"
    ledger = Ledger(path)
    add_shadow_rows(ledger)
    ledger.close()
    newer = tmp_path / "policy.json"
    newer.write_text(json.dumps({**POLICY, "stages": POLICY["stages"][:1]}), encoding="utf-8")
    text = text_of(cli.build(tenant="acme", ledger=path, policy=newer, note="Made for a test."))
    assert ("Note. Made for a test. 4 of the 4 shadowed requests were run with a different policy from the "
            "one described on this page.") in text
    assert "warning: 4 of the 4 shadowed requests" in capsys.readouterr().err
    same = tmp_path / "same.json"
    same.write_text(json.dumps(POLICY, indent=2), encoding="utf-8")  # layout of the file does not matter
    assert "Note." not in text_of(cli.build(tenant="acme", ledger=path, policy=same))
    # The policy frozen again runs the same way: its page is about the same requests.
    again = tmp_path / "again.json"
    again.write_text(json.dumps({**POLICY, "provenance": {"created": "2026-11-17T10:00:00+00:00"}}), encoding="utf-8")
    assert "Note." not in text_of(cli.build(tenant="acme", ledger=path, policy=again))
    assert "Note." not in text_of(cli.build(tenant="nobody", ledger=path))


def test_cli_describes_a_deployments_policy_file_without_changing_the_policy(tmp_path, capsys):
    """A deployment has the proxy's own file, tenant then provider then policy, not one
    bare policy. The tenant's policy is taken from it unchanged, so the digest check
    against the shadow rows still holds."""
    path = tmp_path / "ledger.sqlite3"
    ledger = Ledger(path)
    add_shadow_rows(ledger)
    ledger.close()
    deployed = tmp_path / "shadow-policies.json"
    deployed.write_text(json.dumps({"acme": {"openai": POLICY}, "other": {"openai": {**POLICY, "tenant": "other"}}}),
                        encoding="utf-8")
    assert cli.read_policy(deployed, "acme") == POLICY
    text = text_of(cli.build(tenant="acme", ledger=path, policy=deployed))
    assert "The policy in plain words" in text and "Note." not in text
    with pytest.raises(ValueError, match="holds no policy for tenant 'nobody'"):
        cli.read_policy(deployed, "nobody")
    both = tmp_path / "both.json"
    both.write_text(json.dumps({"acme": {"openai": POLICY, "anthropic": {**POLICY, "task_type": "labels"}}}),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="Choose one with --provider"):
        cli.read_policy(both, "acme")
    assert cli.read_policy(both, "acme", "anthropic")["task_type"] == "labels"
    with pytest.raises(ValueError, match="holds no 'anthropic' policy for tenant 'acme'"):
        cli.read_policy(deployed, "acme", "anthropic")
    # A policy filed under one tenant that names another is still refused.
    crossed = tmp_path / "crossed.json"
    crossed.write_text(json.dumps({"acme": {"openai": {**POLICY, "tenant": "other"}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="names tenant 'other'"):
        cli.read_policy(crossed, "acme")
    output = tmp_path / "report.html"
    cli.main(["--ledger", str(path), "--tenant", "acme", "--policy", str(both), "--provider", "openai",
              "--output", str(output)])
    assert "The policy in plain words" in text_of(output.read_text(encoding="utf-8"))
    # One bare policy is read as before, and --provider is not needed for it.
    bare = tmp_path / "policy.json"
    bare.write_text(json.dumps(POLICY), encoding="utf-8")
    assert cli.read_policy(bare, "acme") == POLICY


def test_cli_warns_about_an_edited_policy_and_refuses_a_bound_written_as_text(tmp_path, capsys):
    frozen = {**POLICY, "provenance": {"seed": 42}}
    frozen["provenance"][DIGEST_FIELD] = policy_digest(frozen)
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps({**frozen, "estimate": {**POLICY["estimate"], "savings": 0.9}}), encoding="utf-8")
    saved = tmp_path / "report.json"
    saved.write_text(json.dumps({"shadow_report": None}), encoding="utf-8")
    text = text_of(cli.build(tenant="acme", report_json=saved, policy=edited))
    assert "edited after freezing" in capsys.readouterr().err and "Certified at this limit not confirmed" in text
    for guarantee in ({"bound": "0.01"}, {"epsilon": 1.5}, {"bound": None}):
        broken = tmp_path / "broken.json"
        broken.write_text(json.dumps({**POLICY, "guarantee": {**POLICY["guarantee"], **guarantee}}), encoding="utf-8")
        with pytest.raises(ValueError):
            cli.read_policy(broken, "acme")


def test_cli_takes_the_tenants_policy_from_the_file_the_proxy_reads(tmp_path, capsys):
    """TINE_SHADOW_POLICIES and TINE_ROUTE_POLICIES files map tenant to provider to policy."""
    claude = {**POLICY, "frontier": "opus", "stages": POLICY["stages"][:1]}
    deployed = tmp_path / "shadow-policies.json"
    deployed.write_text(json.dumps({"acme": {"openai": POLICY, "anthropic": claude},
                                    "zenith": {"anthropic": {**claude, "tenant": "zenith"}}}), encoding="utf-8")
    assert cli.read_policy(deployed, "zenith") == {**claude, "tenant": "zenith"}  # its only policy needs no --provider
    assert cli.read_policy(deployed, "zenith", "anthropic")["frontier"] == "opus"
    assert cli.read_policy(deployed, "acme", "openai") == POLICY
    assert cli.read_policy(deployed, "acme", "anthropic") == claude
    # Every refusal says what the file does hold.
    for tenant, provider, message in (
            ("acme", None, "holds 2 policies for tenant 'acme', for providers 'anthropic', 'openai'. Choose one "
                           "with --provider"),
            ("acme", "vertex", "holds no 'vertex' policy for tenant 'acme'. It is in the proxy's format (tenant to "
                               "provider to policy) and holds that tenant's policy for 'anthropic', 'openai'"),
            ("zenith", "openai", "holds that tenant's policy for 'anthropic'"),
            ("nobody", None, "holds no policy for tenant 'nobody'. It is in the proxy's format (tenant to provider "
                             "to policy) and holds policies for 'acme', 'zenith'")):
        with pytest.raises(ValueError) as refused:
            cli.read_policy(deployed, tenant, provider)
        assert message in str(refused.value) and str(deployed) in str(refused.value)
    assert "Policy version" not in str(refused.value)

    # The page is the one the single policy file gives, shadow digests included.
    path = tmp_path / "ledger.sqlite3"
    ledger = Ledger(path)
    add_shadow_rows(ledger)
    ledger.close()
    single = tmp_path / "policy.json"
    single.write_text(json.dumps(POLICY), encoding="utf-8")
    output = tmp_path / "report.html"
    cli.main(["--ledger", str(path), "--tenant", "acme", "--policy", str(deployed), "--provider", "openai",
              "--generated-at", "2026-11-17", "--output", str(output)])
    page = output.read_text(encoding="utf-8")
    assert page == cli.build(tenant="acme", ledger=path, policy=single, generated_at="2026-11-17")
    assert "Ask mid ." in text_of(page) and "Note." not in text_of(page)
    other = text_of(cli.build(tenant="acme", ledger=path, policy=deployed, provider="anthropic"))
    assert "send the request to opus ." in other and "Ask mid ." not in other
    assert "4 of the 4 shadowed requests were run with a different policy from" in other
    capsys.readouterr()
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--ledger", str(path), "--tenant", "acme", "--policy", str(deployed), "--output", str(output)])
    assert "savings_report:" in str(stopped.value) and "Choose one with --provider" in str(stopped.value)
    assert output.read_text(encoding="utf-8") == page  # a refused run leaves the earlier page alone


def test_cli_runs_the_drift_check_for_a_policy_taken_from_the_file_the_proxy_reads(tmp_path):
    """A policy with a drift baseline, read from a single file and from the proxy's
    tenant-to-provider file: the same page, with the drift rows worked out from the
    baseline and no note about another policy."""
    recorded = {**POLICY, "stages": POLICY["stages"][:1], "drift_baseline": BASELINE,
                "guarantee": {**POLICY["guarantee"], "epsilon": 0.04, "bound": 0.03}}
    path = tmp_path / "ledger.sqlite3"
    ledger = Ledger(path)
    store = ShadowStore(ledger)
    accepted = {"accepted": True, "stage": 0, "served_by": "small-a", "answer": "A", "calls": []}
    for index in range(42):
        store.record(request_id=f"b{index}", tenant="acme", provider="openai", policy=recorded, outcome=accepted,
                     frontier_answer="B" if index < 2 else "A", frontier_cost_usd=1.0)
    ledger.close()
    single, deployed = tmp_path / "policy.json", tmp_path / "shadow-policies.json"
    single.write_text(json.dumps(recorded), encoding="utf-8")
    deployed.write_text(json.dumps({"acme": {"openai": recorded, "anthropic": {**POLICY, "frontier": "opus"}}}),
                        encoding="utf-8")
    page = cli.build(tenant="acme", ledger=path, policy=deployed, provider="openai", generated_at="2026-11-17")
    assert page == cli.build(tenant="acme", ledger=path, policy=single, generated_at="2026-11-17")
    text = text_of(page)
    assert "Drift check no clear sign of drift: 2 of 42 accepted answers differ from the frontier's" in text
    assert "5.89% of requests: the quality limit of 4.00% plus 1.89%" in text and "Note." not in text
    # The tenant's other policy ran none of these requests: the check has nothing to count, and the page says so.
    other = text_of(cli.build(tenant="acme", ledger=path, policy=deployed, provider="anthropic"))
    assert "42 of the 42 shadowed requests were run with a different policy from" in other
    assert "The drift check counts only requests run with this policy" in other
    assert "Drift check no clear sign of drift" not in other


def test_cli_refuses_policy_files_it_cannot_place_and_says_why(tmp_path):
    def refusal(document, tenant="acme", provider=None) -> str:
        path = tmp_path / "policies.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(ValueError) as refused:
            cli.read_policy(path, tenant, provider)
        return str(refused.value)

    assert "holds no tenants" in refusal({})
    assert "holds no policy for tenant 'acme': its entry there is empty" in refusal({"acme": {}})
    # A broken policy inside the proxy's file is named by tenant and provider.
    assert "the openai policy of tenant 'acme': Policy version must be 1" in refusal({"acme": {"openai": {"stages": []}}})
    # Listed under one tenant, frozen for another: never shown beside the first one's figures.
    assert "names tenant 'acme', not 'zed'" in refusal({"zed": {"openai": POLICY}}, tenant="zed")
    # --provider means nothing for a single policy; saying so beats describing the wrong one.
    assert "is not one" in refusal(POLICY, provider="openai")
    assert "Policy version must be 1" in refusal({**POLICY, "version": 2})
    for neither in ([POLICY], {"acme": POLICY}, {"acme": "policy.json"}):
        assert "is neither one frozen policy" in refusal(neither)
    saved = tmp_path / "report.json"
    saved.write_text(json.dumps({"shadow_report": None}), encoding="utf-8")
    with pytest.raises(ValueError, match="give --policy too"):
        cli.build(tenant="acme", report_json=saved, provider="openai")


def test_cli_reports_from_a_backup_of_a_ledger_the_proxy_still_has_open(tmp_path):
    """The main file copied alone has no tables while the rows are in the WAL."""
    import shutil

    from tine.ledger import backup_ledger

    path = tmp_path / "data" / "ledger.sqlite3"
    ledger = Ledger(path)
    ledger.record(tenant="acme", provider="openai", model="small-a", request_body={}, success=True, cost_usd=0.25,
                  routing_cost_usd=0.05, baseline_cost_usd=1.0)
    add_shadow_rows(ledger)
    naive = tmp_path / "naive.sqlite3"
    shutil.copy(path, naive)
    output = tmp_path / "report.html"
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--ledger", str(naive), "--tenant", "acme", "--output", str(output)])
    assert "it has no requests table" in str(stopped.value) and "python -m tine backup-ledger" in str(stopped.value)
    copy = tmp_path / "copy.sqlite3"
    backup_ledger(path, copy)
    cli.main(["--ledger", str(copy), "--tenant", "acme", "--output", str(output)])
    text = text_of(output.read_text(encoding="utf-8"))
    assert "a net saving of $0.70 (70.0%)" in text and "Requests shadowed 4" in text
    assert [item.name for item in tmp_path.iterdir() if item.name.startswith("copy")] == ["copy.sqlite3"]
    ledger.close()


def test_a_ledger_from_before_skip_reasons_still_reports_and_is_upgraded(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    Ledger(path).close()
    with sqlite3.connect(path) as old:
        old.execute("CREATE TABLE shadow_runs (request_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, provider TEXT NOT "
                    "NULL, created_at TEXT NOT NULL, policy_sha256 TEXT NOT NULL, accepted INTEGER NOT NULL, stage "
                    "INTEGER, served_by TEXT, matches_frontier INTEGER, calls_json TEXT NOT NULL, shadow_cost_usd "
                    "REAL, frontier_cost_usd REAL)")
        old.execute("INSERT INTO shadow_runs VALUES ('r1','acme','openai','t','d',0,NULL,NULL,NULL,'[]',0.0,1.0)")
    _, shadow = cli.reports_from_ledger(path, "acme")  # read-only: no column is added
    assert shadow["shadowed_requests"] == 1 and shadow["sent_to_frontier_for_tools"] == 0
    # Its rows do not say how their policy ran: they count for the very file only.
    _, checked = cli.reports_from_ledger(path, "acme", POLICY)
    assert (checked["drift_requests"], checked["drift_other_policy_requests"]) == (0, 1)
    assert "1 of the 1 shadowed requests were run with a different policy" in cli.policy_mismatch_note(
        path, "acme", POLICY)
    ledger = Ledger(path)
    ShadowStore(ledger)
    columns = {row["name"] for row in ledger._db.execute("PRAGMA table_info(shadow_runs)")}
    assert {"skip_reason", "policy_chain_sha256"} <= columns
    assert ShadowStore(ledger).report("acme", policies={"policy": POLICY})["drift_other_policy_requests"] == 1
    ledger.close()


def test_cli_leaves_out_the_shadow_report_when_the_ledger_has_no_shadow_table(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    Ledger(path).close()
    ledger_report, shadow_report = cli.reports_from_ledger(path, "acme")
    assert shadow_report is None and ledger_report["requests"] == 0
    assert "Shadow mode" not in text_of(cli.build(tenant="acme", ledger=path)).replace("Shadow mode is not", "")


def test_cli_builds_from_a_saved_report_and_refuses_mismatches(tmp_path, capsys):
    saved = tmp_path / "replay.json"
    saved.write_text(json.dumps({"shadow_report": {"tenant": "acme", "shadowed_requests": 2, "policy_would_accept": 1,
                                                   "policy_would_accept_share": 0.5}}), encoding="utf-8")
    assert "Of 2 shadowed requests" in cli.build(tenant="acme", report_json=saved)
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(POLICY), encoding="utf-8")
    output = tmp_path / "report.html"
    for arguments in (["--report-json", str(saved), "--tenant", "someone-else"],
                      ["--report-json", str(policy_path), "--tenant", "acme"],
                      ["--ledger", str(tmp_path / "missing.sqlite3"), "--tenant", "acme"]):
        with pytest.raises(SystemExit) as stopped:
            cli.main([*arguments, "--output", str(output)])
        assert "savings_report:" in str(stopped.value)
    saved.write_text(json.dumps({"shadow_report": {"shadowed_requests": 2}}), encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["--report-json", str(saved), "--tenant", "zed", "--policy", str(policy_path), "--output", str(output)])
    # A report that is not an object, and an output path that cannot be written, end cleanly too.
    saved.write_text(json.dumps({"shadow_report": [1], "ledger_report": "x"}), encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--report-json", str(saved), "--tenant", "acme", "--output", str(output)])
    assert "is not a JSON object" in str(stopped.value)
    saved.write_text(json.dumps({"shadow_report": {"shadowed_requests": 2}}), encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--report-json", str(saved), "--tenant", "acme", "--output", str(tmp_path)])
    assert "savings_report:" in str(stopped.value)
    assert not output.exists()
    # An integer too long for a float is shown as not known, not a traceback.
    saved.write_text('{"shadow_report": {"shadowed_requests": 3, "frontier_cost_usd": 1' + "0" * 400 + "}}",
                     encoding="utf-8")
    cli.main(["--report-json", str(saved), "--tenant", "acme", "--note", "A replay.", "--output", str(output)])
    text = text_of(output.read_text(encoding="utf-8"))
    assert "their costs are not known, so no saving is projected" in text and "Note. A replay." in text


def drifted(ledger: Ledger, matching: int = 18, differing: int = 12) -> ShadowStore:
    """Accepted answers of which ``differing`` differ from the frontier's: cheap models
    that agree on wrong answers, which also makes the projected saving look larger."""
    store = ShadowStore(ledger)
    accepted = {"accepted": True, "stage": 0, "served_by": "small-a", "answer": "A",
                "calls": [{"model": "small-a", "cost_usd": 0.1, "error": None}]}
    for index in range(matching + differing):
        store.record(request_id=f"d{index}", tenant="acme", provider="openai", policy=POLICY, outcome=accepted,
                     frontier_answer="A" if index < matching else "B", frontier_cost_usd=1.0)
    return store


def test_a_drift_warning_heads_the_page_above_the_saving():
    report = drifted(Ledger()).report("acme", epsilon=0.02)
    sentences = headline_sentences(None, report)
    assert sentences[0] == report["drift_warning"] and sentences[1].startswith("Of 30 shadowed requests")
    assert headline(None, report).startswith("Cannot confirm the certification on this traffic: 12 of 30 accepted "
                                             "cheaper answers differ from the frontier model's answer, 40.00% of "
                                             "the 30 shadowed requests")
    page = render(None, report, tenant="acme", generated_at="now", policy=POLICY)
    # Shown first, set apart above the title line, and not repeated as the title.
    assert page.index('class="kicker"') < page.index('class="alarm"') < page.index("<h1>")
    assert "Cannot confirm" not in page[page.index("<h1>"):page.index("</h1>")]
    text = text_of(page)
    assert text.count("Cannot confirm the certification on this traffic") == 2  # headline, and the shadow section
    assert "Warning. Cannot confirm the certification" in text
    assert "Accepted answers that differ from the frontier model's 12 (40.0% of those compared)" in text
    assert "Drift check warning" in text and "Checked against the policy's quality limit" not in text
    assert ("Differing share the certification allows for 12.00% of requests: the quality limit of 2.00% plus a "
            "default 10.00% (the policy file records no baseline)") in text
    calm = drifted(Ledger(), matching=30, differing=0).report("acme", epsilon=0.02)
    page = render(None, calm, tenant="acme", generated_at="now")
    assert 'class="alarm"' not in page and "Drift check rough check, no warning: 0 of 30" in text_of(page)
    # A report with no warning field (older JSON), or no shadowed request, shows none.
    assert 'class="alarm"' not in render(None, {**report, "drift_warning": None}, tenant="acme", generated_at="now")
    assert 'class="alarm"' not in render(None, {**report, "shadowed_requests": 0}, tenant="acme", generated_at="now")


BASELINE = {"parts": ["certify", "test"], "answer_compare": "exact", "tasks": 692, "accepted": 612, "compared": 612,
            "differing": 16, "differing_lost": 9, "differing_not_lost": 7}


def test_the_page_shows_what_the_drift_check_allows_for_and_where_that_comes_from():
    recorded = {**POLICY, "stages": POLICY["stages"][:1], "drift_baseline": BASELINE,
                "guarantee": {**POLICY["guarantee"], "epsilon": 0.04, "bound": 0.03}}
    store = ShadowStore(Ledger())
    accepted = {"accepted": True, "stage": 0, "served_by": "small-a", "answer": "A", "calls": []}
    for index in range(42):
        store.record(request_id=f"b{index}", tenant="acme", provider="openai", policy=recorded, outcome=accepted,
                     frontier_answer="B" if index < 2 else "A", frontier_cost_usd=1.0)
    report = store.report("acme", policies={"policy": recorded})
    page = render(None, report, tenant="acme", generated_at="now", policy=recorded)
    text = text_of(page)
    assert 'class="alarm"' not in page
    assert ("Differing share the certification allows for 5.89% of requests: the quality limit of 4.00% plus 1.89% "
            "for answers that differed without a loss on 692 graded tasks") in text
    assert ("Differing share the certification allows for 5.89% of requests: the quality limit of 4.00% plus 1.89% "
            "for answers that differed without a loss on 692 graded tasks; 6.66% of accepted answers") in text
    assert "Drift check no clear sign of drift: 2 of 42 accepted answers differ from the frontier's" in text
    assert "left out of the drift check" not in text and "Drift check is for the policy on" not in text
    assert ("When the policy was frozen, 7 of its 692 certify and test tasks had an accepted answer that differed "
            "from the frontier model's without being a loss; the drift check allows for up to 1.89% on top of the "
            "quality limit.") in text
    # A policy file frozen before baselines were recorded says so; one with no stages has no drift check to describe.
    older = text_of(render(None, report, tenant="acme", generated_at="now", policy=POLICY))
    assert ("This policy file records no drift baseline, so the drift check uses a default allowance of 10 points "
            "and shows only large changes.") in older and "When the policy was frozen, 7 of its" not in older
    for unusable in (None, {}, {"tasks": 0, "differing_not_lost": 0}, {"tasks": 5, "differing_not_lost": 9},
                     {"tasks": "692", "differing_not_lost": 7}, {"tasks": 692, "differing_not_lost": -1}):
        assert "records no drift baseline" in render(None, None, tenant="acme", generated_at="now",
                                                     policy={**POLICY, "drift_baseline": unusable})
    assert "drift" not in render(None, None, tenant="acme", generated_at="now", policy={**POLICY, "stages": []})
    # Text from a policy file is escaped, and a warning with a baseline still sits above the title.
    assert "<script>" not in render(None, None, tenant="acme", generated_at="now",
                                    policy={**recorded, "drift_baseline": {**BASELINE, "parts": [HOSTILE]}})
    for index in range(30):
        store.record(request_id=f"w{index}", tenant="acme", provider="openai", policy=recorded, outcome=accepted,
                     frontier_answer="B", frontier_cost_usd=1.0)
    page = render(None, store.report("acme", policies={"policy": recorded}), tenant="acme", generated_at="now")
    assert page.index('class="kicker"') < page.index('class="alarm"') < page.index("<h1>")
    assert "That is clearly more than the 5.89% the certification allows for" in text_of(page)


def test_a_report_saved_before_the_new_drift_fields_renders_as_it_did():
    """A saved report holds the sentences of the check that wrote it. The page prints
    them as they are and adds no row the report has nothing for."""
    saved = {"shadowed_requests": 30, "policy_would_accept": 30, "policy_would_accept_share": 1.0,
             "accepted_compared_with_frontier": 30, "accepted_matching_frontier": 29,
             "accepted_matching_frontier_share": 29 / 30, "accepted_differing_from_frontier": 1,
             "accepted_differing_from_frontier_share": 1 / 30, "drift_requests": 30, "drift_share": 1 / 30,
             "drift_epsilon": 0.04, "drift_min_compared": 30, "drift_warning": None,
             "drift_check": "within the limit: 1 of 30 accepted answers differ from the frontier's, 3.33% of the 30 "
                            "shadowed requests whose answer was compared with the frontier's or sent to the "
                            "frontier, at most the policy's quality limit of 4.00%"}
    text = text_of(render(None, saved, tenant="acme", generated_at="now"))
    assert "Drift check within the limit: 1 of 30 accepted answers differ" in text
    assert "Differing share the certification allows for" not in text
    # One saved before any drift field has neither row.
    older = {key: value for key, value in saved.items() if "drift" not in key and "differing" not in key}
    text = text_of(render(None, older, tenant="acme", generated_at="now"))
    assert "Drift check" not in text and "differ from the frontier model's" not in text


def test_the_page_shows_what_the_sample_left_out_beside_the_projection():
    ledger = Ledger()
    store = add_shadow_rows(ledger)
    for name, times in (("skipped_busy", 3), ("failed", 1), ("streamed", 2)):
        for _ in range(times):
            store.count("acme", name)
    report = store.report("acme")
    assert (report["sampled_requests"], report["shadow_coverage"]) == (8, 0.5)
    sentences = headline_sentences(None, report)
    assert sentences[1] == ("Shadow mode ran on 4 of 8 sampled requests (50.0%); the rest were skipped (3 while shadow "
                            "runs were busy and 1 because the shadow run failed), so busy periods count for less "
                            "than they should. 2 more sampled requests were streamed, and shadow mode does not run "
                            "streamed requests.")
    text = text_of(render(None, report, tenant="acme", generated_at="now"))
    for expected in ("Projected saving $2.70 (90.0%) Sampled requests shadow mode could have run 8 (50.0% shadowed)",
                     "Skipped because shadow runs were busy 3", "Skipped because shadowing had stopped 0",
                     "Shadow runs that failed before they were recorded 1",
                     "Sampled requests that were streamed, never shadowed 2"):
        assert expected in text, expected
    # Under live routing the same sentence follows the projection it qualifies.
    routed = headline_sentences(routed_ledger().report("acme"), report)
    assert routed[routed.index(next(s for s in routed if s.startswith("Projected, not measured"))) + 1] == sentences[1]
    # Nothing left out, or a report from before the counts: no sentence, and no rows without counts.
    full = add_shadow_rows(Ledger()).report("acme")
    assert len(headline_sentences(None, full)) == 1
    old = {key: value for key, value in report.items() if key not in (
        "sampled_requests", "skipped_busy", "skipped_stopped", "failed_shadow_runs", "streamed_not_shadowed",
        "shadow_coverage")}
    assert len(headline_sentences(None, old)) == 1
    assert "Sampled requests" not in text_of(render(None, old, tenant="acme", generated_at="now"))


def test_the_page_shows_when_shadow_mode_held_back_for_the_providers_rate_limit():
    store = add_shadow_rows(Ledger())
    for name, times in (("skipped_rate_limited", 2), ("skipped_rate_cap", 1)):
        for _ in range(times):
            store.count("acme", name)
    reason = "real traffic got HTTP 429 from openai; the reply asked to wait 30 seconds"
    report = {**store.report("acme"), "shadow_paused": {
        "anthropic": None, "openai": {"paused_until": "2026-11-17T12:00:30+00:00", "seconds_left": 30.0,
                                      "reason": reason}}}
    assert headline_sentences(None, report)[1] == (
        "Shadow mode ran on 4 of 7 sampled requests (57.1%); the rest were skipped (2 while shadow mode was paused "
        "for the provider's rate limit and 1 over the shadow call cap per minute), so busy periods count for less "
        "than they should.")
    text = text_of(render(None, report, tenant="acme", generated_at="now"))
    for expected in ("Skipped while shadow mode was paused for the provider's rate limit 2",
                     "Skipped over the shadow call cap per minute 1",
                     "Shadow runs left out because the provider refused a call (429 or 529) 0",
                     "Paused for a provider's rate limit when the report was read anthropic: not paused; openai: "
                     f"paused until 2026-11-17T12:00:30+00:00, because {reason}"):
        assert expected in text, expected
    # A report from before these counts, or one read from the ledger (no pause state), shows no such rows.
    old = {key: value for key, value in report.items()
           if key not in ("skipped_rate_limited", "skipped_rate_cap", "rate_limited_runs", "shadow_paused")}
    assert "rate limit" not in text_of(render(None, old, tenant="acme", generated_at="now"))


def test_cli_checks_differing_answers_against_the_described_policys_limit(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    ledger = Ledger(path)
    drifted(ledger)
    ledger.close()
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(POLICY), encoding="utf-8")
    page = cli.build(tenant="acme", ledger=path, policy=policy_path)
    assert 'class="alarm"' in page and "clearly more than 12.00%: the quality limit of 2.00% plus a default" in page
    assert 'class="alarm"' not in cli.build(tenant="acme", ledger=path)  # no policy, no limit to check against
    # Another policy file is checked on its own requests only: none here, and the note says so.
    other = tmp_path / "other.json"
    other.write_text(json.dumps({**POLICY, "stages": POLICY["stages"][:1]}), encoding="utf-8")
    text = text_of(cli.build(tenant="acme", ledger=path, policy=other))
    assert "Warning." not in text and "Drift check not checked yet: 0 accepted answers compared" in text
    assert ("30 of the 30 shadowed requests were run with a different policy from the one described on this "
            "page. The shadow figures add all of them together. The drift check counts only requests run with "
            "this policy, or with a file of the same stages, answer pattern and comparison.") in text
    # The page says how many requests the check left out, beside counts that cover them all.
    assert "Accepted answers that differ from the frontier model's 12 (40.0% of those compared)" in text
    assert ("Requests run with another policy, left out of the drift check 30 Requests the drift check counted 0 "
            "Drift check not checked yet") in text


def holdout_ledger(path=None, *, routed_cost: float = 0.1, held: int = 30) -> Ledger:
    """Live routing with a frontier holdout: thirty routed requests (cheap answers with
    estimated baselines, and some escalations) and ``held`` held out for the frontier."""
    ledger = Ledger(path) if path else Ledger()
    for index in range(30):
        hard = index % 5 == 0
        ledger.record(tenant="acme", provider="openai", model="big" if hard else "small-a",
                      request_body={"q": index}, success=True, holdout=False,
                      cost_usd=1.0 if hard else routed_cost, routing_cost_usd=0.05,
                      baseline_cost_usd=1.0, baseline_estimated=not hard)
    for index in range(held):
        ledger.record(tenant="acme", provider="openai", model="big", request_body={"held": index}, success=True,
                      holdout=True, cost_usd=0.9 + 0.2 * (index % 2), routing_cost_usd=0.0, baseline_cost_usd=1.0)
    return ledger


def test_the_holdout_saving_leads_the_page_with_its_interval_and_estimates_stay_apart():
    report = holdout_ledger().report("acme")
    estimate = report["holdout_estimate"]
    sentences = headline_sentences(report, None)
    assert sentences[0] == (
        "Measured under routing, from a random frontier holdout: routed requests cost "
        f"{percent(estimate['saving_fraction'], rounding='down')} less per request than requests held out for the "
        f"frontier model (95% interval for the saving: {percent(estimate['saving_fraction_low'], rounding='down')} "
        f"to {percent(estimate['saving_fraction_high'], rounding='down')}), on 30 routed requests and 30 held out. "
        "It is an estimate from a random sample, and it does not measure quality.")
    assert estimate["saving_fraction"] == pytest.approx(1 - (6 * 1.05 + 24 * 0.15) / 30)
    assert any(sentence.startswith("Estimated, not measured") for sentence in sentences[1:])
    assert any("escalated to it or were held out" in sentence and "the holdout figure above" in sentence
               for sentence in sentences)
    page = render(report, None, tenant="acme", generated_at="now")
    title = page[page.index("<h1>"):page.index("</h1>")]
    assert "random frontier holdout" in title
    text = text_of(page)
    for expected in (
        "Measured under routing: random frontier holdout",
        "Routed requests with known costs 30", "Held-out requests with known costs 30",
        "Mean cost per routed request, answer and routing $0.33",
        "Mean cost per held-out request, the frontier model $1.00",
        f"Saving per request, measured from the holdout {percent(estimate['saving_fraction'], rounding='down')}",
        "95% interval for the saving", "delta method",
        "The holdout saving is an estimate from a random sample.",
        estimate["scope"],
    ):
        assert expected in text, expected
    # The estimated figure stays in its own table, after the holdout one.
    holdout_table = text[text.index("Measured under routing: random"):text.index("Measured against the frontier model")]
    assert "estimated" not in holdout_table.lower().replace("an estimate from a random sample", "")


def test_a_holdout_with_routed_costs_not_fully_known_reads_as_an_upper_limit():
    ledger = holdout_ledger()
    for index in range(10):  # escalations after a failed cheap call: routing cost not known
        ledger.record(tenant="acme", provider="openai", model="big", request_body={"failed": index}, success=True,
                      holdout=False, cost_usd=1.0, routing_cost_usd=None)
    report = ledger.report("acme")
    estimate = report["holdout_estimate"]
    assert estimate["saving_is_upper_limit"] is True
    first = headline_sentences(report, None)[0]
    assert first.startswith("Measured under routing, from a random frontier holdout: routed requests cost at most "
                            f"{percent(estimate['saving_fraction'], rounding='down')} less per request")
    assert "95% interval for that upper limit" in first
    assert "on 40 routed requests, 10 of them counted at the part of their cost that is known" in first
    text = text_of(render(report, None, tenant="acme", generated_at="now"))
    for expected in ("Counted at the known part of their cost, routed 10",
                     "Mean cost per routed request, answer and routing, at least",
                     f"Saving per request, measured from the holdout at most "
                     f"{percent(estimate['saving_fraction'], rounding='down')}",
                     "the routed mean is a lower limit and the saving an upper limit"):
        assert expected in text, expected
    # Without such requests neither the headline nor the table reads as a limit.
    plain_report = holdout_ledger().report("acme")
    assert "at most" not in headline_sentences(plain_report, None)[0]
    plain = text_of(render(plain_report, None, tenant="acme", generated_at="now"))
    assert "Mean cost per routed request, answer and routing $" in plain
    assert "measured from the holdout at most" not in plain and "the saving an upper limit." not in plain


def test_a_holdout_too_small_for_a_figure_shows_counts_only():
    report = holdout_ledger(held=29).report("acme")
    assert report["holdout_estimate"]["saving_fraction"] is None
    assert not headline_sentences(report, None)[0].startswith("Measured under routing")
    text = text_of(render(report, None, tenant="acme", generated_at="now"))
    assert "Held-out requests with known costs 29" in text
    assert "not shown until each group has 30 requests with known costs" in text
    assert "Mean cost per held-out request, the frontier model not known" in text


def test_a_holdout_that_shows_routing_cost_more_calls_it_a_loss():
    report = holdout_ledger(routed_cost=2.0).report("acme")
    first = headline_sentences(report, None)[0]
    assert "more per request than requests held out" in first and "so there is no saving" in first
    assert "less per request" not in first


def test_cli_shows_the_holdout_estimate_from_a_ledger_file(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    holdout_ledger(path).close()
    output = tmp_path / "report.html"
    cli.main(["--ledger", str(path), "--tenant", "acme", "--output", str(output), "--generated-at", "2026-11-17"])
    text = text_of(output.read_text(encoding="utf-8"))
    assert text.count("Measured under routing, from a random frontier holdout") == 1
    assert "Held-out requests with known costs 30" in text


def test_a_drift_notice_is_shown_with_the_shadow_figures_and_not_as_an_alarm():
    medqa = {**BASELINE, "tasks": 556, "accepted": 512, "compared": 512, "differing": 13, "differing_lost": 6}
    recorded = {**POLICY, "stages": POLICY["stages"][:1], "drift_baseline": medqa,
                "guarantee": {**POLICY["guarantee"], "epsilon": 0.04, "bound": 0.03}}
    store = ShadowStore(Ledger())
    accepted = {"accepted": True, "stage": 0, "served_by": "small-a", "answer": "A", "calls": []}
    for index in range(1000):
        outcome = accepted if index % 25 < 23 else {**accepted, "accepted": False, "stage": None, "served_by": None}
        store.record(request_id=f"n{index}", tenant="acme", provider="openai", policy=recorded, outcome=outcome,
                     frontier_answer="B" if index % 25 < 2 else "A", frontier_cost_usd=1.0)
    report = store.report("acme", policies={"policy": recorded})
    assert report["drift_check"] == "notice" and report["drift_warning"] is None
    page = render(None, report, tenant="acme", generated_at="now", policy=recorded)
    text = text_of(page)
    assert 'class="alarm"' not in page and "Warning." not in text and "Drift check notice" in text
    assert text.count("Accepted answers differ from the frontier's more often than on the graded tasks: 80 of 920") == 1
    assert headline_sentences(None, report)[0].startswith("Of 1,000 shadowed requests")
    # No shadowed request, no notice.
    assert "more often than on the graded tasks" not in render(None, {**report, "shadowed_requests": 0},
                                                               tenant="acme", generated_at="now")


def test_the_page_names_the_policy_the_drift_check_is_for_when_there_are_several():
    openai = {**POLICY, "stages": POLICY["stages"][:1]}
    anthropic = {**openai, "frontier": "claude"}
    store = ShadowStore(Ledger())
    accepted = {"accepted": True, "stage": 0, "served_by": "small-a", "answer": "A", "calls": []}
    for index in range(70):
        used, provider = (openai, "openai") if index < 40 else (anthropic, "anthropic")
        store.record(request_id=f"p{index}", tenant="acme", provider=provider, policy=used, outcome=accepted,
                     frontier_answer="B" if index >= 55 else "A", frontier_cost_usd=1.0)
    report = store.report("acme", policies={"openai": openai, "anthropic": anthropic})
    text = text_of(render(None, report, tenant="acme", generated_at="now"))
    assert "Accepted answers that differ from the frontier model's 15 (21.5% of those compared)" in text
    assert "Drift check is for the policy on anthropic Drift check warning" in text
    assert "15 of 30 accepted cheaper answers differ" in text and "left out of the drift check" not in text


def test_the_policy_section_describes_the_drift_check_only_where_it_applies():
    """A report saved before the check used a baseline was made with another check, and
    a policy whose stages are all named checks has none."""
    rough = "the drift check uses a default allowance of 10 points"
    old = {"shadowed_requests": 200, "accepted_compared_with_frontier": 102, "accepted_differing_from_frontier": 25,
           "drift_check": "warning", "drift_epsilon": 0.04,
           "drift_warning": "Cannot confirm the certification on this traffic: 25 of 102 accepted cheaper answers "
                            "differ, 12.50% of the 200, above the policy's quality limit of 4.00%."}
    text = text_of(render(None, old, tenant="acme", generated_at="now", policy=POLICY))
    assert "Warning. Cannot confirm the certification" in text and rough not in text
    assert "drift baseline" not in text and "When the policy was frozen, 7 of its" not in text_of(
        render(None, old, tenant="acme", generated_at="now", policy={**POLICY, "drift_baseline": BASELINE}))
    # With a report of this check, or none, the sentence is there.
    new = ShadowStore(Ledger()).report("acme", policies={"policy": POLICY})
    for report in (None, new):
        assert rough in text_of(render(None, report, tenant="acme", generated_at="now", policy=POLICY))
    # A policy with only named checks: nothing it accepts is compared.
    code = {**POLICY, "stages": [{"models": ["mid"], "check": "tests+judge:sonnet"}]}
    store = ShadowStore(Ledger())
    for index in range(40):
        store.record(request_id=f"c{index}", tenant="acme", provider="openai", policy=code, frontier_answer="x",
                     frontier_cost_usd=1.0, outcome={"accepted": True, "comparable": False, "stage": 0,
                                                     "served_by": "mid", "answer": "y", "calls": []})
    report = store.report("acme", policies={"policy": code})
    text = text_of(render(None, report, tenant="acme", generated_at="now", policy=code))
    assert rough not in text and "Differing share the certification allows for" not in text
    assert ("Drift check not checked: this policy's answers are accepted by a named check and are never compared "
            "with the frontier's") in text
    assert ("This policy's answers are accepted by a named check and are never compared with the frontier model's, "
            "so it has no drift check.") in text
    # A baseline count too large to be one is described as no baseline, not a traceback.
    huge = {**POLICY, "drift_baseline": {**BASELINE, "tasks": 10**30}}
    assert "records no drift baseline" in render(None, None, tenant="acme", generated_at="now", policy=huge)


def test_cancelled_shadow_run_is_reported_without_projecting_its_savings():
    from tine.shadow import CANCELLED_REASON

    store = add_shadow_rows(Ledger())
    store.record(request_id="cancelled", tenant="acme", provider="openai", policy=POLICY,
                 outcome={"accepted": False, "stage": None, "served_by": None, "answer": None,
                          "calls": [{"model": "small-a", "cost_usd": 0.1, "error": None}]},
                 frontier_answer=None, frontier_cost_usd=1.0, skip_reason=CANCELLED_REASON)
    report = store.report("acme")
    assert report["shadowed_requests"] == 4 and report["sampled_requests"] == 5
    assert "1 because the shadow run was cancelled" in headline_sentences(None, report)[1]
    page = text_of(render(None, report, tenant="acme", generated_at="now"))
    assert "Shadow runs left out because they were cancelled 1" in page
