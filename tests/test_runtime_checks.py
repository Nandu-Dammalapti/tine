import asyncio
import json

import httpx
import pytest

from tine.runtime_checks import build_checks
from tine.shadow import shadow_stages


def check_reply(*, stop_reason="end_turn", tool_type=None, threshold=None, cost=0.03, verdict_text=None):
    async def scenario():
        text = (verdict_text if verdict_text is not None else
                json.dumps({"verdict": "accept", "probability": 0.9, "reason": "looks correct"}))
        content = [{"type": "text", "text": text}]
        if tool_type:
            content.append({"type": tool_type, "id": "tool-1", "name": "review", "input": {}})
        payload = {"content": content}
        if stop_reason is not None:
            payload["stop_reason"] = stop_reason
        calls = []

        def judge(request):
            calls.append(request)
            return httpx.Response(200, json=payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(judge)) as upstream:
            steps = [{"type": "judge", "model": "judge", "threshold": threshold}]
            checks = build_checks(
                {"review": steps}, upstream=upstream, tenant="tenant", provider="openai",
                body={"messages": [{"role": "user", "content": "Fix this bug"}]},
                anthropic_url="https://judge.example/v1/messages", anthropic_key="test-key",
                cost_of=lambda *args: cost,
            )
            policy = {"version": 1, "tenant": "tenant", "frontier": "frontier",
                      "guarantee": {"certified": True, "epsilon": 0.04, "delta": 0.05, "bound": 0.03},
                      "stages": [{"models": ["cheap"], "check": "review"}]}

            async def candidate(model):
                return {"model": model, "answer": "patch", "cost_usd": 0.01,
                        "payload": {"choices": [{"message": {"content": "patch"}, "finish_reason": "stop"}]}}

            outcome = await shadow_stages(policy, candidate, checks)
            assert len(calls) == 1
            return outcome

    return asyncio.run(scenario())


@pytest.mark.parametrize("stop_reason", ["max_tokens", "pause_turn", "refusal", "tool_use", "unknown", None])
@pytest.mark.parametrize("threshold", [None, 0.8])
def test_unfinished_judge_approval_rejects_candidate_and_keeps_cost(stop_reason, threshold):
    outcome = check_reply(stop_reason=stop_reason, threshold=threshold)
    assert outcome["accepted"] is False
    check = outcome["checks"][0]
    assert check["cost_usd"] == 0.03
    assert check["steps"] == [{"type": "judge", "passed": False, "cost_usd": 0.03,
                               "reason": "not_a_finished_judge_reply"}]


@pytest.mark.parametrize("tool_type", ["tool_use", "server_tool_use"])
def test_judge_tool_call_cannot_be_used_as_a_final_approval(tool_type):
    outcome = check_reply(tool_type=tool_type)
    assert outcome["accepted"] is False
    assert outcome["checks"][0]["cost_usd"] == 0.03
    assert outcome["checks"][0]["steps"] == [{"type": "judge", "passed": False, "cost_usd": 0.03,
                                              "reason": "not_a_finished_judge_reply"}]


@pytest.mark.parametrize("stop_reason", ["end_turn", "stop_sequence"])
@pytest.mark.parametrize("cost", [0.03, None])
def test_completed_judge_approval_retains_acceptance_and_known_or_unknown_cost(stop_reason, cost):
    outcome = check_reply(stop_reason=stop_reason, threshold=0.8, cost=cost)
    assert outcome["accepted"] is True
    assert outcome["checks"][0]["cost_usd"] == cost


@pytest.mark.parametrize("deadline", [False, True])
def test_interrupted_check_preserves_completed_step_costs(deadline):
    from tine.policy import run_stages_async

    async def scenario():
        entered = asyncio.Event()

        async def webhook(request):
            if request.url.path == "/first":
                return httpx.Response(200, json={"passed": True, "cost_usd": 0.03})
            entered.set()
            await asyncio.Event().wait()

        async def candidate(model):
            return {"model": model, "answer": "x", "cost_usd": 0.01}

        async with httpx.AsyncClient(transport=httpx.MockTransport(webhook)) as upstream:
            checks = build_checks(
                {"review": [{"type": "webhook", "url": "https://checks/first"},
                            {"type": "webhook", "url": "https://checks/second"}]},
                upstream=upstream, tenant="tenant", provider="openai", body={},
                anthropic_url="https://judge/messages", anthropic_key="test", cost_of=lambda *args: 0.03)
            policy = {"version": 1, "frontier": "frontier",
                      "guarantee": {"certified": True, "epsilon": 0.04, "delta": 0.05, "bound": 0.03},
                      "stages": [{"models": ["cheap"], "check": "review"}]}
            audit = {}
            task = asyncio.create_task(run_stages_async(
                policy, candidate, checks=checks, audit=audit, deadline_seconds=0.05 if deadline else None))
            await asyncio.wait_for(entered.wait(), 2)
            if deadline:
                outcome = await task
                assert not outcome["accepted"]
                assert outcome["checks"] == audit["checks"]
            else:
                task.cancel("shutdown")
                with pytest.raises(asyncio.CancelledError, match="shutdown"):
                    await task
            assert audit["calls"] == [{"model": "cheap", "cost_usd": 0.01, "error": None}]
            assert len(audit["checks"]) == 1
            check = audit["checks"][0]
            assert check["cost_usd"] is None and check["known_cost_usd"] == 0.03
            assert check["error"] == ("DeadlineExceeded" if deadline else "CancelledError")
            assert check["steps"] == [
                {"type": "webhook", "passed": True, "cost_usd": 0.03},
                {"type": "webhook", "passed": False, "cost_usd": None, "error": check["error"]}]
    asyncio.run(scenario())


@pytest.mark.parametrize("text", [
    '{"verdict":"reject","verdict":"accept","probability":0.99}',
    '{"verdict":"accept","probability":0.01,"probability":0.99}',
    '{"example":{"verdict":"accept","probability":0.99},"verdict":"reject","probability":0.01}',
    '{"example":{"verdict":"accept","probability":0.99}}',
    '{"verdict":"accept","probability":true}',
    '{"verdict":"accept","probability":' + '9' * 400 + '}',
])
@pytest.mark.parametrize("threshold", [None, 0.8])
def test_invalid_or_nested_approvals_do_not_accept_and_keep_judge_cost(text, threshold):
    outcome = check_reply(verdict_text=text, threshold=threshold)
    assert outcome["accepted"] is False
    check = outcome["checks"][0]
    assert check["cost_usd"] == 0.03
    assert check["steps"] == [{"type": "judge", "passed": False, "cost_usd": 0.03}]


def test_valid_approval_with_braces_in_its_reason_is_usable():
    text = json.dumps({"verdict": "accept", "probability": 0.9, "reason": 'handles {"key": "value"}'})
    outcome = check_reply(verdict_text=text, threshold=0.8)
    assert outcome["accepted"] is True
    assert outcome["checks"][0]["cost_usd"] == 0.03


@pytest.mark.parametrize("reply", [
    '{"passed":false,"passed":true,"cost_usd":0.02}',
    '{"passed":true,"passed":false,"cost_usd":0.02}',
    '{"passed":true,"cost_usd":0.02,"cost_usd":0}',
    '{"passed":true,"cost_usd":0.02,"details":{"passed":false,"passed":true}}',
])
@pytest.mark.parametrize("earlier_step", [False, True])
def test_duplicate_webhook_fields_reject_and_preserve_earlier_spending(reply, earlier_step):
    from tine.policy import run_stages_async

    async def scenario():
        requests = []

        def webhook(request):
            requests.append(request.url.path)
            if request.url.path == "/first":
                return httpx.Response(200, json={"passed": True, "cost_usd": 0.03})
            if request.url.path == "/ambiguous":
                return httpx.Response(200, content=reply)
            pytest.fail("Steps after an ambiguous reply must not run")

        paths = (["first"] if earlier_step else []) + ["ambiguous", "later"]
        async with httpx.AsyncClient(transport=httpx.MockTransport(webhook)) as upstream:
            checks = build_checks(
                {"tests": [{"type": "webhook", "url": f"https://checks.example/{path}"} for path in paths]},
                upstream=upstream, tenant="tenant", provider="openai", body={"messages": []},
                anthropic_url="", anthropic_key="", cost_of=lambda *args: None,
            )
            policy = {"version": 1, "frontier": "frontier",
                      "guarantee": {"certified": True, "epsilon": 0.04, "delta": 0.05, "bound": 0.03},
                      "stages": [{"models": ["cheap"], "check": "tests"}]}

            async def candidate(model):
                return {"model": model, "payload": {}, "cost_usd": 0.01}

            outcome = await run_stages_async(policy, candidate, checks=checks)
        assert outcome["accepted"] is False  # caller must use the frontier
        assert outcome["calls"] == [{"model": "cheap", "cost_usd": 0.01, "error": None}]
        check = outcome["checks"][0]
        assert check["cost_usd"] is None and check["error"] == "webhook ValueError"
        assert check.get("known_cost_usd", 0) == (0.03 if earlier_step else 0)
        assert check["steps"][-1] == {"type": "webhook", "passed": False,
                                      "cost_usd": None, "error": "webhook ValueError"}
        assert requests == (["/first"] if earlier_step else []) + ["/ambiguous"]

    asyncio.run(scenario())


@pytest.mark.parametrize("passed", [False, True])
def test_unambiguous_webhook_fields_keep_verdict_and_cost(passed):
    async def scenario():
        # The same key in separate objects is unambiguous.
        reply = {"passed": passed, "cost_usd": 0.02, "details": [{"id": 1}, {"id": 2}]}
        async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json=reply))) as upstream:
            checks = build_checks(
                {"tests": [{"type": "webhook", "url": "https://checks.example/tests"}]},
                upstream=upstream, tenant="tenant", provider="openai", body={"messages": []},
                anthropic_url="", anthropic_key="", cost_of=lambda *args: None,
            )
            result = await checks["tests"]({"model": "cheap", "payload": {}})
        assert result["passed"] is passed and result["cost_usd"] == 0.02
        assert "error" not in result

    asyncio.run(scenario())
