from __future__ import annotations

import json
import pytest

from swarm_evals.grpo import (
    DistillerUsage,
    GRPOUpdate,
    build_grpo_distiller_messages,
    distill_grpo_advantage,
    format_worker_digest,
    parse_opencode_jsonl,
    strip_openrouter_prefix,
)


SAMPLE_OPENCODE_JSONL = "\n".join(
    [
        json.dumps({"type": "step_start", "sessionID": "ses_abc123", "timestamp": 1000}),
        json.dumps(
            {
                "type": "tool_use",
                "sessionID": "ses_abc123",
                "part": {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "input": {"command": "pytest -q"},
                        "output": "3 passed in 0.4s",
                    },
                },
            }
        ),
        json.dumps(
            {
                "type": "text",
                "sessionID": "ses_abc123",
                "part": {"type": "text", "text": "Fixed the bug."},
            }
        ),
        json.dumps(
            {
                "type": "step_finish",
                "sessionID": "ses_abc123",
                "part": {
                    "cost": 0.0012,
                    "tokens": {
                        "input": 2000,
                        "output": 450,
                        "reasoning": 120,
                        "cache": {"read": 8000, "write": 0},
                    },
                },
            }
        ),
    ]
)


def test_parse_opencode_jsonl_extracts_metrics() -> None:
    trace = parse_opencode_jsonl(SAMPLE_OPENCODE_JSONL, worker_id="worker-1", cycle=1)
    assert trace.session_id == "ses_abc123"
    assert trace.turns == 1
    assert trace.input_tokens == 10000
    assert trace.cached_tokens == 8000
    assert trace.output_tokens == 450
    assert trace.reasoning_tokens == 120
    assert trace.cost_usd == pytest.approx(0.0012)
    assert len(trace.tool_events) == 1
    assert trace.tool_events[0]["tool"] == "bash"


def test_strip_openrouter_prefix() -> None:
    assert (
        strip_openrouter_prefix("openrouter/deepseek/deepseek-v4.1-flash-1214")
        == "deepseek/deepseek-v4.1-flash-1214"
    )
    assert (
        strip_openrouter_prefix("deepseek/deepseek-v4.1-flash-1214")
        == "deepseek/deepseek-v4.1-flash-1214"
    )


def test_build_grpo_distiller_messages_uses_training_free_grpo_format() -> None:
    t1 = parse_opencode_jsonl(SAMPLE_OPENCODE_JSONL, worker_id="worker-1", cycle=1)
    t2 = parse_opencode_jsonl("", worker_id="worker-2", cycle=1)
    prior = GRPOUpdate(
        cycle=1,
        good_responses=["worker-1: ran pytest"],
        bad_responses=["worker-2: no tool calls"],
        comparative_analysis="worker-1 verified behavior early.",
        winner_worker_id="worker-1",
        task_solved=False,
        experiences=["Early testing: Run pytest early to verify hypotheses."],
        usage=DistillerUsage(),
    )
    msgs = build_grpo_distiller_messages(
        task_instruction="Fix the parser",
        traces=[t1, t2],
        cycle_num=2,
        prior_update=prior,
    )
    assert len(msgs) == 2
    assert "<Working Agent Objective>" in msgs[0]["content"]
    assert "<Existing Experiences>" in msgs[1]["content"]
    assert "Early testing: Run pytest early" in msgs[1]["content"]
    assert "pytest -q" in format_worker_digest(t1)


@pytest.mark.asyncio
async def test_distill_grpo_advantage_parses_openrouter_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "usage": {
                    "prompt_tokens": 5000,
                    "completion_tokens": 300,
                    "prompt_tokens_details": {"cached_tokens": 1000},
                    "cost": 0.0004,
                },
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "good_responses": ["worker-1: Passed pytest"],
                                    "bad_responses": [],
                                    "comparative_analysis": "worker-1 fixed parser.py and verified tests.",
                                    "winner_worker_id": "worker-1",
                                    "task_solved": True,
                                    "experiences": [
                                        "Parser tests: Run pytest -q after modifying parser.py."
                                    ],
                                }
                            )
                        }
                    }
                ],
            }

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, url: str, json: dict, headers: dict) -> FakeResponse:
            assert json["model"] == "deepseek/deepseek-v4.1-flash-1214"
            assert headers["Authorization"] == "Bearer test-key"
            return FakeResponse()

    import swarm_evals.grpo as grpo_mod

    monkeypatch.setattr(grpo_mod.httpx, "AsyncClient", FakeClient)

    t1 = parse_opencode_jsonl(SAMPLE_OPENCODE_JSONL, worker_id="worker-1", cycle=1)
    update = await distill_grpo_advantage(
        task_instruction="Fix parser",
        traces=[t1],
        cycle_num=1,
        model_name="openrouter/deepseek/deepseek-v4.1-flash-1214",
        api_key="test-key",
    )
    assert update.winner_worker_id == "worker-1"
    assert update.task_solved is True
    assert update.usage.prompt_tokens == 5000
    assert update.usage.cost_usd == pytest.approx(0.0004)
    assert update.experiences == [
        "Parser tests: Run pytest -q after modifying parser.py."
    ]
