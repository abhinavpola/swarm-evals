from __future__ import annotations

import asyncio
import copy
import json
import os
import shlex
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal, override

from pydantic import Field

from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.opencode import (
    OpenCode,
    OpenCodeOptions,
    build_opencode_provider_config,
)
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from swarm_evals.grpo import (
    GRPOUpdate,
    WorkerCycleTrace,
    distill_grpo_advantage,
    parse_opencode_jsonl,
)
from swarm_evals.prompts import (
    build_control_worker_prompt,
    build_live_grpo_initial_prompt,
    build_live_grpo_tail_update,
    build_wave_worker_prompt,
)


SWARMCHAT_PORT = 8484
SWARMCHAT_DATA_DIR = "/tmp/swarmchat-data"
SWARMCHAT_URL = f"http://127.0.0.1:{SWARMCHAT_PORT}"


class SwarmGRPOOptions(OpenCodeOptions):
    n_workers: int = Field(
        default=8,
        ge=1,
        description="Number of concurrent OpenCode workers in the swarm.",
    )
    turns_per_cycle: int = Field(
        default=8,
        ge=1,
        description="Turn cadence per GRPO cycle for LiveGRPOSwarmAgent.",
    )
    wave_turns: int = Field(
        default=15,
        ge=1,
        description="Turns per wave for WaveGRPOSwarmAgent.",
    )
    max_cycles: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional ceiling on cycles/waves. None = natural termination "
            "(task_solved or Harbor's per-task timeout)."
        ),
    )


class BaseSwarmAgent(OpenCode):
    """Base Harbor InstalledAgent running N concurrent OpenCode workers + SwarmChat."""

    options_model = SwarmGRPOOptions
    options: SwarmGRPOOptions
    arm_name: Literal["control", "live_grpo", "wave_grpo"] = "control"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._all_traces: list[WorkerCycleTrace] = []
        self._grpo_updates: list[GRPOUpdate] = []

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        await self._install_swarmchat(environment)

    async def _install_swarmchat(self, environment: BaseEnvironment) -> None:
        """Install zero-dependency swarmchat inside the container (pip or direct bundle fallback)."""
        check = await self.exec_as_agent(
            environment,
            command="command -v swarmchat >/dev/null 2>&1 && echo OK || echo MISSING",
        )
        if "OK" in (check.stdout or ""):
            return

        pip_try = await self.exec_as_agent(
            environment,
            command=(
                "python3 -m pip install --quiet --break-system-packages swarmchat 2>/dev/null "
                "|| python3 -m pip install --quiet swarmchat 2>/dev/null "
                "|| pip3 install --quiet swarmchat 2>/dev/null || true; "
                "command -v swarmchat >/dev/null 2>&1 && echo OK || echo MISSING"
            ),
        )
        if "OK" in (pip_try.stdout or ""):
            return

        # Bulletproof fallback: upload the pure-stdlib swarmchat package from our host venv.
        import swarmchat as host_swarmchat

        pkg_dir = Path(host_swarmchat.__file__).resolve().parent
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tar_path = Path(tmp.name)
        try:
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(pkg_dir, arcname="swarmchat")
            await environment.upload_file(tar_path, "/tmp/swarmchat-pkg.tar.gz")
        finally:
            tar_path.unlink(missing_ok=True)

        await self.exec_as_root(
            environment,
            command=(
                "mkdir -p /opt/swarmchat && "
                "tar -xzf /tmp/swarmchat-pkg.tar.gz -C /opt/swarmchat && "
                "printf '#!/bin/sh\\nPYTHONPATH=/opt/swarmchat exec python3 -m swarmchat \"$@\"\\n' "
                "> /usr/local/bin/swarmchat && "
                "chmod +x /usr/local/bin/swarmchat && "
                "rm -f /tmp/swarmchat-pkg.tar.gz"
            ),
        )

    def _build_swarm_opencode_config(self, step_limit: int | None) -> str:
        """Build ~/.config/opencode/opencode.json including a `swarm-worker` agent definition."""
        config: dict[str, Any] = {}
        providers = build_opencode_provider_config(
            self._execution_model_name() if self.model_name else None,
            self.model_connection,
            native_config=self._opencode_config,
            explicit_env=self._extra_env,
            skip_model_parsing=self.skip_model_parsing,
            base_url=self._execution_base_url,
            model_api_key_name=self._model_api_key_name,
            model_api_format=self._model_api_format,
        )
        config = self._deep_merge(copy.deepcopy(self._DEFAULT_CONFIG), config)
        config = self._deep_merge(config, self._opencode_config)
        if providers:
            config["provider"] = providers

        worker_cfg: dict[str, Any] = {
            "mode": "primary",
            "permission": {"*": "allow"},
        }
        if step_limit is not None:
            worker_cfg["steps"] = step_limit

        config = self._deep_merge(config, {"agent": {"swarm-worker": worker_cfg}})
        config_json = json.dumps(config, indent=2)
        return (
            "mkdir -p ~/.config/opencode && "
            f"echo {shlex.quote(config_json)} > ~/.config/opencode/opencode.json"
        )

    def _worker_ids(self) -> list[str]:
        return [f"worker-{i}" for i in range(1, self.options.n_workers + 1)]

    async def _start_swarmchat(
        self, environment: BaseEnvironment, worker_ids: list[str]
    ) -> dict[str, str]:
        """Start SwarmChat server inside the container, register all workers, and create #general."""
        setup_lines = [
            f"rm -rf {SWARMCHAT_DATA_DIR} && mkdir -p {SWARMCHAT_DATA_DIR}",
            (
                f"nohup swarmchat serve --data {SWARMCHAT_DATA_DIR} "
                f"--host 127.0.0.1 --port {SWARMCHAT_PORT} --min-free 0 "
                ">/tmp/swarmchat-server.log 2>&1 &"
            ),
            (
                "for _i in $(seq 1 40); do "
                f"[ -f {SWARMCHAT_DATA_DIR}/admin.token ] && break; sleep 0.25; "
                "done"
            ),
        ]
        await self.exec_as_agent(environment, command=" && ".join(setup_lines))

        tokens: dict[str, str] = {}
        for idx, wid in enumerate(worker_ids, start=1):
            res = await self.exec_as_agent(
                environment,
                command=(
                    f"swarmchat --json admin add {shlex.quote(wid)} "
                    f"--name {shlex.quote(f'Worker {idx}')} --data {SWARMCHAT_DATA_DIR}"
                ),
            )
            token = self._parse_swarmchat_token(res.stdout or "")
            if not token:
                raise RuntimeError(
                    f"Failed to register SwarmChat user {wid}: stdout={res.stdout!r} stderr={res.stderr!r}"
                )
            tokens[wid] = token

        members_csv = ",".join(worker_ids)
        first_token = tokens[worker_ids[0]]
        await self.exec_as_agent(
            environment,
            command=(
                f"swarmchat channel create general --public "
                f"--members {shlex.quote(members_csv)} "
                f"--description 'Shared swarm coordination channel' "
                f"--server {SWARMCHAT_URL} --token {shlex.quote(first_token)}"
            ),
        )
        return tokens

    @staticmethod
    def _parse_swarmchat_token(stdout: str) -> str | None:
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("token"):
                    return str(obj["token"])
            except json.JSONDecodeError:
                continue
        return None

    def _base_env(self) -> dict[str, str]:
        env = dict(self.model_connection.env)
        env["OPENCODE_FAKE_VCS"] = "git"
        return env

    def _resolve_openrouter_api_key(self) -> str:
        key = self.model_connection.env.get("OPENROUTER_API_KEY") or os.environ.get(
            "OPENROUTER_API_KEY"
        )
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is required for the GRPO distiller (set in .env or environment)."
            )
        return key

    async def _run_single_opencode_turn_batch(
        self,
        *,
        environment: BaseEnvironment,
        worker_id: str,
        cycle: int,
        prompt: str,
        base_env: dict[str, str],
        session_id: str | None = None,
        workdir: str | None = None,
        swarmchat_token: str | None = None,
        use_swarm_agent: bool = True,
    ) -> WorkerCycleTrace:
        """Upload prompt, run one OpenCode cycle for a single worker, and parse its JSONL output."""
        prompt_path = f"/tmp/opencode-prompt-{worker_id}-c{cycle}-{uuid.uuid4().hex[:8]}.txt"
        await self._upload_config_text(
            environment,
            content=prompt,
            remote_path=prompt_path,
            filename=f"{worker_id}-cycle-{cycle}-prompt.txt",
        )

        # Isolate XDG dirs per worker so concurrent OpenCode processes never contend on one SQLite DB.
        worker_env = dict(base_env)
        worker_env["XDG_DATA_HOME"] = (
            self.environment_logs_dir / "opencode" / worker_id / "xdg-data"
        ).as_posix()
        worker_env["XDG_STATE_HOME"] = (
            self.environment_logs_dir / "opencode" / worker_id / "xdg-state"
        ).as_posix()
        if swarmchat_token:
            worker_env["SWARMCHAT_SERVER"] = SWARMCHAT_URL
            worker_env["SWARMCHAT_TOKEN"] = swarmchat_token

        log_rel = f"{worker_id}-cycle-{cycle}.jsonl"
        remote_log = (self.environment_logs_dir / log_rel).as_posix()

        cli_flags = self.build_cli_flags()
        parts = [
            "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh;",
            f"mkdir -p {shlex.quote(worker_env['XDG_DATA_HOME'])} {shlex.quote(worker_env['XDG_STATE_HOME'])};",
            f"opencode --model={shlex.quote(self._execution_model_name())} run --format=json --thinking",
            "--dangerously-skip-permissions",
        ]
        if use_swarm_agent:
            parts.append("--agent swarm-worker")
        if session_id:
            parts.append(f"--session {shlex.quote(session_id)}")
        if workdir:
            parts.append(f"--dir {shlex.quote(workdir)}")
        if cli_flags:
            parts.append(cli_flags)

        cmd = (
            " ".join(parts)
            + f" 2>&1 <{shlex.quote(prompt_path)} | stdbuf -oL tee {shlex.quote(remote_log)}"
        )

        result = await self.exec_as_agent(environment, command=cmd, env=worker_env)
        raw_output = result.stdout or ""

        # Mirror JSONL to host logs_dir immediately for crash/timeout observability.
        host_log_path = self.logs_dir / log_rel
        try:
            host_log_path.write_text(raw_output, encoding="utf-8")
        except OSError:
            pass

        trace = parse_opencode_jsonl(raw_output, worker_id=worker_id, cycle=cycle)
        if session_id and not trace.session_id:
            trace.session_id = session_id
        return trace

    def _persist_swarm_artifacts(self) -> None:
        summary = {
            "arm": self.arm_name,
            "model": self.model_name,
            "n_workers": self.options.n_workers,
            "turns_per_cycle": self.options.turns_per_cycle,
            "wave_turns": self.options.wave_turns,
            "total_worker_cycles": len(self._all_traces),
            "total_grpo_cycles": len(self._grpo_updates),
            "metrics": self._aggregate_metrics(),
            "traces": [t.to_dict() for t in self._all_traces],
        }
        try:
            (self.logs_dir / "swarm_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            (self.logs_dir / "grpo_cycles.json").write_text(
                json.dumps([u.to_dict() for u in self._grpo_updates], indent=2),
                encoding="utf-8",
            )
        except OSError:
            self.logger.exception("Failed writing swarm artifacts to %s", self.logs_dir)

    def _aggregate_metrics(self) -> dict[str, Any]:
        worker_in = sum(t.input_tokens for t in self._all_traces)
        worker_out = sum(t.output_tokens for t in self._all_traces)
        worker_cache = sum(t.cached_tokens for t in self._all_traces)
        worker_cost = sum(t.cost_usd for t in self._all_traces)

        dist_in = sum(u.usage.prompt_tokens for u in self._grpo_updates)
        dist_out = sum(u.usage.completion_tokens for u in self._grpo_updates)
        dist_cache = sum(u.usage.cached_tokens for u in self._grpo_updates)
        dist_cost = sum(u.usage.cost_usd for u in self._grpo_updates)

        return {
            "input_tokens": worker_in + dist_in,
            "output_tokens": worker_out + dist_out,
            "cached_tokens": worker_cache + dist_cache,
            "cost_usd": round(worker_cost + dist_cost, 6),
            "worker_cost_usd": round(worker_cost, 6),
            "distiller_cost_usd": round(dist_cost, 6),
        }

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        self._persist_swarm_artifacts()
        agg = self._aggregate_metrics()
        context.n_input_tokens = agg["input_tokens"]
        context.n_output_tokens = agg["output_tokens"]
        context.n_cache_tokens = agg["cached_tokens"]
        if agg["cost_usd"] > 0:
            context.cost_usd = agg["cost_usd"]


class ControlSwarmAgent(BaseSwarmAgent):
    """Arm 1: N concurrent OpenCode workers coordinating over SwarmChat on a shared workspace."""

    arm_name: Literal["control", "live_grpo", "wave_grpo"] = "control"

    @staticmethod
    @override
    def name() -> str:
        return "swarm-control"

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        if not self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")

        base_env = self._base_env()
        await self.exec_as_agent(
            environment, command=self._build_swarm_opencode_config(step_limit=None), env=base_env
        )
        worker_ids = self._worker_ids()
        tokens = await self._start_swarmchat(environment, worker_ids)

        tasks = [
            self._run_single_opencode_turn_batch(
                environment=environment,
                worker_id=wid,
                cycle=1,
                prompt=build_control_worker_prompt(
                    instruction, wid, worker_ids
                ),
                base_env=base_env,
                swarmchat_token=tokens[wid],
            )
            for wid in worker_ids
        ]
        traces = await asyncio.gather(*tasks)
        self._all_traces.extend(traces)
        self._persist_swarm_artifacts()


class LiveGRPOSwarmAgent(BaseSwarmAgent):
    """Arm 3: N concurrent workers + SwarmChat + turn-based tail-injected GRPO policy updates."""

    arm_name: Literal["control", "live_grpo", "wave_grpo"] = "live_grpo"

    @staticmethod
    @override
    def name() -> str:
        return "swarm-live-grpo"

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        if not self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")

        api_key = self._resolve_openrouter_api_key()
        base_env = self._base_env()
        await self.exec_as_agent(
            environment,
            command=self._build_swarm_opencode_config(
                step_limit=self.options.turns_per_cycle
            ),
            env=base_env,
        )

        worker_ids = self._worker_ids()
        tokens = await self._start_swarmchat(environment, worker_ids)
        sessions: dict[str, str | None] = {wid: None for wid in worker_ids}
        prior_update: GRPOUpdate | None = None
        cycle = 0

        while self.options.max_cycles is None or cycle < self.options.max_cycles:
            cycle += 1
            tasks = []
            for wid in worker_ids:
                if prior_update is None:
                    prompt = build_live_grpo_initial_prompt(
                        instruction,
                        wid,
                        worker_ids,
                    )
                else:
                    prompt = build_live_grpo_tail_update(prior_update)

                tasks.append(
                    self._run_single_opencode_turn_batch(
                        environment=environment,
                        worker_id=wid,
                        cycle=cycle,
                        prompt=prompt,
                        base_env=base_env,
                        session_id=sessions[wid],
                        swarmchat_token=tokens[wid],
                    )
                )

            traces = list(await asyncio.gather(*tasks))
            self._all_traces.extend(traces)
            for t in traces:
                if t.session_id:
                    sessions[t.worker_id] = t.session_id

            update = await distill_grpo_advantage(
                task_instruction=instruction,
                traces=traces,
                cycle_num=cycle,
                model_name=self.model_name,
                api_key=api_key,
                prior_update=prior_update,
            )
            self._grpo_updates.append(update)
            prior_update = update
            self._persist_swarm_artifacts()

            all_finished_early = all(
                0 < t.turns < self.options.turns_per_cycle for t in traces
            )
            if update.task_solved or all_finished_early:
                break


class WaveGRPOSwarmAgent(BaseSwarmAgent):
    """Arm 4: Turn-based isolated waves -> GRPO selection + policy patch -> fresh worker respawn."""

    arm_name: Literal["control", "live_grpo", "wave_grpo"] = "wave_grpo"

    @staticmethod
    @override
    def name() -> str:
        return "swarm-wave-grpo"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        # Arm 4 uses zero mid-wave chatter, so only OpenCode is required inside the container.
        await OpenCode.install(self, environment)

    async def _detect_workdir(self, environment: BaseEnvironment) -> str:
        res = await self.exec_as_agent(environment, command="pwd")
        for line in reversed((res.stdout or "").strip().splitlines()):
            line = line.strip()
            if line.startswith("/"):
                return line
        return "/app"

    async def _copy_dir(
        self, environment: BaseEnvironment, src: str, dst: str
    ) -> None:
        cmd = (
            f"mkdir -p {shlex.quote(dst)} && "
            f"find {shlex.quote(dst)} -mindepth 1 -maxdepth 1 -exec rm -rf {{}} + && "
            f"(cp -a --reflink=auto {shlex.quote(src)}/. {shlex.quote(dst)}/ 2>/dev/null "
            f"|| cp -a {shlex.quote(src)}/. {shlex.quote(dst)}/)"
        )
        await self.exec_as_agent(environment, command=cmd)

    async def _summarize_workspace_diff(
        self, environment: BaseEnvironment, base_dir: str, worker_dir: str
    ) -> str:
        res = await self.exec_as_agent(
            environment,
            command=(
                f"diff -rq {shlex.quote(base_dir)} {shlex.quote(worker_dir)} "
                "2>/dev/null | head -n 40 || true"
            ),
        )
        return (res.stdout or "").strip()

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        if not self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")

        api_key = self._resolve_openrouter_api_key()
        base_env = self._base_env()
        await self.exec_as_agent(
            environment,
            command=self._build_swarm_opencode_config(step_limit=self.options.wave_turns),
            env=base_env,
        )

        workdir = await self._detect_workdir(environment)
        base_snapshot = "/tmp/swarm-wave-base"
        await self._copy_dir(environment, workdir, base_snapshot)

        worker_ids = self._worker_ids()
        prior_update: GRPOUpdate | None = None
        wave = 0

        while self.options.max_cycles is None or wave < self.options.max_cycles:
            wave += 1
            wave_root = f"/tmp/swarm-waves/wave-{wave}"
            worker_dirs = {wid: f"{wave_root}/{wid}" for wid in worker_ids}

            await asyncio.gather(
                *(
                    self._copy_dir(environment, base_snapshot, wdir)
                    for wdir in worker_dirs.values()
                )
            )

            # Fresh XDG dirs per wave ensure completely clean contexts with zero stale history.
            wave_prompt = build_wave_worker_prompt(
                instruction=instruction,
                prior_update=prior_update,
            )
            tasks = [
                self._run_single_opencode_turn_batch(
                    environment=environment,
                    worker_id=f"{wid}-w{wave}",
                    cycle=wave,
                    prompt=wave_prompt,
                    base_env=base_env,
                    session_id=None,
                    workdir=worker_dirs[wid],
                    swarmchat_token=None,
                )
                for wid in worker_ids
            ]
            traces = list(await asyncio.gather(*tasks))

            # Normalize worker_id back to `worker-1..N` for consistent ranking & promotion.
            for trace, wid in zip(traces, worker_ids):
                trace.worker_id = wid

            diffs = await asyncio.gather(
                *(
                    self._summarize_workspace_diff(
                        environment, base_snapshot, worker_dirs[wid]
                    )
                    for wid in worker_ids
                )
            )
            for trace, diff_summary in zip(traces, diffs):
                trace.workspace_diff_summary = diff_summary

            self._all_traces.extend(traces)

            update = await distill_grpo_advantage(
                task_instruction=instruction,
                traces=traces,
                cycle_num=wave,
                model_name=self.model_name,
                api_key=api_key,
                prior_update=prior_update,
            )
            self._grpo_updates.append(update)
            prior_update = update

            # Promote the winning workspace back into the container's live workdir + next base.
            winner_dir = worker_dirs.get(update.winner_worker_id, worker_dirs[worker_ids[0]])
            await self._copy_dir(environment, winner_dir, workdir)
            await self._copy_dir(environment, winner_dir, base_snapshot)
            await self.exec_as_agent(
                environment, command=f"rm -rf {shlex.quote(wave_root)}"
            )
            self._persist_swarm_artifacts()

            if update.task_solved:
                break
