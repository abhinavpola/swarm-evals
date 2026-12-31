from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from harbor.models.agent.context import AgentContext

from swarm_evals.agents import (
    ControlSwarmAgent,
    LiveGRPOSwarmAgent,
    WaveGRPOSwarmAgent,
)
from swarm_evals.grpo import DistillerUsage, GRPOUpdate


@dataclass
class FakeExecResult:
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0


class FakeEnvironment:
    """Minimal mock of Harbor's BaseEnvironment for testing all 3 swarm arms offline."""

    def __init__(self, turns_per_run: int = 1) -> None:
        self.commands: list[tuple[str, dict[str, str] | None]] = []
        self.uploaded_files: dict[str, str] = {}
        self.default_user = None
        self.turns_per_run = turns_per_run

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> FakeExecResult:
        self.commands.append((command, env))
        if command.strip() == "pwd" or "pwd" in command.split():
            return FakeExecResult(stdout="/app\n")
        if "swarmchat --json admin add" in command:
            return FakeExecResult(stdout=json.dumps({"token": "tok_fake_123"}) + "\n")
        if "diff -rq" in command:
            return FakeExecResult(
                stdout="Files /tmp/swarm-wave-base/a.py and /tmp/worker/a.py differ\n"
            )
        if "opencode --model=" in command:
            sid = "ses_worker_resumed" if "--session" in command else "ses_worker_init"
            events: list[dict[str, Any]] = [{"type": "step_start", "sessionID": sid}]
            for _ in range(self.turns_per_run):
                events.append(
                    {
                        "type": "step_finish",
                        "sessionID": sid,
                        "part": {
                            "cost": 0.002,
                            "tokens": {
                                "input": 1000,
                                "output": 200,
                                "cache": {"read": 500, "write": 0},
                            },
                        },
                    }
                )
            events.append(
                {
                    "type": "text",
                    "sessionID": sid,
                    "part": {"type": "text", "text": "Made progress on task."},
                }
            )
            return FakeExecResult(stdout="\n".join(json.dumps(e) for e in events))
        return FakeExecResult(stdout="OK\n")

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.uploaded_files[target_path] = Path(source_path).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_control_swarm_agent_runs_n_workers_and_aggregates_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    env = FakeEnvironment()
    agent = ControlSwarmAgent(
        logs_dir=tmp_path,
        model_name="openrouter/deepseek/deepseek-v4.1-flash-1214",
        n_workers=4,
    )
    ctx = AgentContext()
    await agent.run("Solve task X", env, ctx)
    agent.populate_context_post_run(ctx)

    opencode_cmds = [c for c, _ in env.commands if "opencode --model=" in c]
    assert len(opencode_cmds) == 4
    assert ctx.n_input_tokens == 4 * 1500
    assert ctx.n_cache_tokens == 4 * 500
    assert ctx.n_output_tokens == 4 * 200
    assert ctx.cost_usd == pytest.approx(0.008)
    assert (tmp_path / "swarm_summary.json").exists()


@pytest.mark.asyncio
async def test_live_grpo_resumes_sessions_with_tail_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    calls = {"count": 0}

    async def fake_distill(**kwargs: Any) -> GRPOUpdate:
        calls["count"] += 1
        return GRPOUpdate(
            cycle=kwargs["cycle_num"],
            good_responses=["worker-1: checked Makefile"],
            bad_responses=["worker-2: edited vendor/"],
            comparative_analysis="Makefile target defines build.",
            winner_worker_id="worker-1",
            task_solved=(calls["count"] >= 2),
            experiences=[
                "Build check: Check Makefile first and do not edit vendor/."
            ],
            usage=DistillerUsage(prompt_tokens=2000, completion_tokens=100, cost_usd=0.0005),
        )

    import swarm_evals.agents as agents_mod

    monkeypatch.setattr(agents_mod, "distill_grpo_advantage", fake_distill)

    # Simulate workers hitting the full 8-turn cycle limit so Cycle 2 triggers
    env = FakeEnvironment(turns_per_run=8)
    agent = LiveGRPOSwarmAgent(
        logs_dir=tmp_path,
        model_name="openrouter/deepseek/deepseek-v4.1-flash-1214",
        n_workers=3,
        turns_per_cycle=8,
        max_cycles=3,
    )
    ctx = AgentContext()
    await agent.run("Solve task Y", env, ctx)
    agent.populate_context_post_run(ctx)

    assert calls["count"] == 2
    opencode_cmds = [c for c, _ in env.commands if "opencode --model=" in c]
    assert len(opencode_cmds) == 6  # 2 cycles x 3 workers
    resumed_cmds = [c for c in opencode_cmds if "--session ses_worker_init" in c]
    assert len(resumed_cmds) == 3  # Cycle 2 resumed all 3 sessions in-place
    tail_prompts = [txt for path, txt in env.uploaded_files.items() if "-c2-" in path]
    assert len(tail_prompts) == 3
    assert all("[G0]. Build check: Check Makefile first" in p for p in tail_prompts)
    assert ctx.cost_usd == pytest.approx(6 * 8 * 0.002 + 2 * 0.0005)


@pytest.mark.asyncio
async def test_wave_grpo_uses_identical_iid_prompts_and_promotes_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    calls = {"count": 0}

    async def fake_distill(**kwargs: Any) -> GRPOUpdate:
        calls["count"] += 1
        assert any(t.workspace_diff_summary for t in kwargs["traces"])
        return GRPOUpdate(
            cycle=kwargs["cycle_num"],
            good_responses=["worker-2: clean diff in a.py"],
            bad_responses=["worker-1: edited b.py"],
            comparative_analysis="a.py controls routing.",
            winner_worker_id="worker-2",
            task_solved=(calls["count"] >= 2),
            experiences=["Routing fix: Patch a.py rather than b.py."],
            usage=DistillerUsage(prompt_tokens=3000, completion_tokens=150, cost_usd=0.0007),
        )

    import swarm_evals.agents as agents_mod

    monkeypatch.setattr(agents_mod, "distill_grpo_advantage", fake_distill)

    env = FakeEnvironment()
    agent = WaveGRPOSwarmAgent(
        logs_dir=tmp_path,
        model_name="openrouter/deepseek/deepseek-v4.1-flash-1214",
        n_workers=3,
        wave_turns=15,
        max_cycles=3,
    )
    ctx = AgentContext()
    await agent.run("Solve task Z", env, ctx)
    agent.populate_context_post_run(ctx)

    assert calls["count"] == 2
    opencode_cmds = [c for c, _ in env.commands if "opencode --model=" in c]
    assert len(opencode_cmds) == 6
    # Wave workers must NEVER pass --session (always fresh context)
    assert all("--session" not in c for c in opencode_cmds)
    # All wave-1 workers receive identical raw task prompt (zero persona confounder)
    w1_prompts = [txt for path, txt in env.uploaded_files.items() if "-c1-" in path]
    assert w1_prompts == ["Solve task Z", "Solve task Z", "Solve task Z"]
    # All wave-2 workers receive identical task + Training-Free GRPO experience block
    w2_prompts = [txt for path, txt in env.uploaded_files.items() if "-c2-" in path]
    assert len(set(w2_prompts)) == 1
    assert "[G0]. Routing fix: Patch a.py rather than b.py." in w2_prompts[0]
    # Winner workspace (/tmp/swarm-waves/wave-1/worker-2) promoted back to /app
    promoted = [
        c for c, _ in env.commands if "/tmp/swarm-waves/wave-1/worker-2/. /app/" in c
    ]
    assert len(promoted) == 1
    assert (tmp_path / "grpo_cycles.json").exists()
