#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv


ARM_IMPORTS = {
    "control": "swarm_evals:ControlSwarmAgent",
    "live_grpo": "swarm_evals:LiveGRPOSwarmAgent",
    "wave_grpo": "swarm_evals:WaveGRPOSwarmAgent",
}

DEFAULT_MODEL = "openrouter/deepseek/deepseek-v4.1-flash-1214"
DEFAULT_DATASET = "terminal-bench/terminal-bench-cpu-only@4.1.0"


def build_harbor_command(
    *,
    arm: str,
    model: str,
    dataset: str,
    n_workers: int,
    turns_per_cycle: int,
    wave_turns: int,
    max_cycles: int | None,
    include_tasks: list[str],
    n_tasks: int | None,
    n_samples: int,
    n_concurrent: int,
    job_prefix: str,
    jobs_dir: str,
    dry_run: bool,
    env_file: Path,
) -> list[str]:
    harbor_bin = Path(sys.executable).parent / "harbor"
    cmd = [
        str(harbor_bin) if harbor_bin.exists() else "harbor",
        "run",
        "-d",
        dataset,
        "-a",
        ARM_IMPORTS[arm],
        "-m",
        model,
        "--ak",
        f"n_workers={n_workers}",
        "--ak",
        f"turns_per_cycle={turns_per_cycle}",
        "--ak",
        f"wave_turns={wave_turns}",
        "-k",
        str(n_samples),
        "-n",
        str(n_concurrent),
        "-o",
        jobs_dir,
        "--job-name",
        f"{job_prefix}-{arm}",
        "--yes",
    ]
    if env_file.exists():
        cmd.extend(["--env-file", str(env_file)])
    if max_cycles is not None:
        cmd.extend(["--ak", f"max_cycles={max_cycles}"])
    for task_pattern in include_tasks:
        cmd.extend(["-i", task_pattern])
    if n_tasks is not None:
        cmd.extend(["-l", str(n_tasks)])
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def summarize_jobs(jobs_dir: Path) -> None:
    if not jobs_dir.exists():
        print(f"No jobs directory found at {jobs_dir}")
        return

    rows = []
    for summary_path in sorted(jobs_dir.rglob("swarm_summary.json")):
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        trial_dir = summary_path.parent.parent
        result_path = trial_dir / "result.json"
        reward = None
        if result_path.exists():
            res = json.loads(result_path.read_text(encoding="utf-8"))
            vr = res.get("verifier_result") or {}
            rewards = vr.get("rewards") or {}
            reward = rewards.get("reward")
        metrics = data.get("metrics") or {}
        rows.append(
            {
                "arm": data.get("arm"),
                "trial": trial_dir.name,
                "reward": reward,
                "cost_usd": metrics.get("cost_usd", 0.0),
                "input_tokens": metrics.get("input_tokens", 0),
                "cached_tokens": metrics.get("cached_tokens", 0),
                "output_tokens": metrics.get("output_tokens", 0),
                "grpo_cycles": data.get("total_grpo_cycles", 0),
            }
        )

    if not rows:
        print(f"No swarm_summary.json files found under {jobs_dir}")
        return

    header = (
        f"{'ARM':<12} {'TRIAL':<32} {'REWARD':>7} {'COST($)':>9} "
        f"{'IN_TOK':>10} {'CACHE%':>7} {'OUT_TOK':>9} {'CYCLES':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        in_tok = r["input_tokens"] or 0
        cache_pct = (100.0 * r["cached_tokens"] / in_tok) if in_tok else 0.0
        reward_str = "-" if r["reward"] is None else f"{r['reward']:.2f}"
        print(
            f"{str(r['arm']):<12} {r['trial'][:32]:<32} {reward_str:>7} "
            f"{r['cost_usd']:>9.4f} {in_tok:>10} {cache_pct:>6.1f}% "
            f"{r['output_tokens']:>9} {r['grpo_cycles']:>6}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run 3-arm swarm GRPO evaluations on Terminal-Bench 4.1 via Harbor."
    )
    parser.add_argument(
        "--arm",
        choices=("control", "live_grpo", "wave_grpo", "all"),
        default="all",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--n-workers", type=int, default=8)
    parser.add_argument("--turns-per-cycle", type=int, default=8)
    parser.add_argument("--wave-turns", type=int, default=15)
    parser.add_argument("--max-cycles", type=int, default=None)
    parser.add_argument(
        "-i",
        "--include-task",
        action="append",
        default=[],
        help="Glob pattern of TB 4.1 task name(s) to include (repeatable).",
    )
    parser.add_argument("-l", "--n-tasks", type=int, default=None)
    parser.add_argument("-k", "--n-samples", type=int, default=1)
    parser.add_argument("-n", "--n-concurrent", type=int, default=1)
    parser.add_argument("--job-prefix", default="tb41-n8")
    parser.add_argument("--jobs-dir", default="jobs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--summarize",
        type=Path,
        default=None,
        help="Summarize completed swarm runs under this jobs directory and exit.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    env_file = repo_root / ".env"
    if env_file.exists():
        load_dotenv(env_file)

    if args.summarize is not None:
        summarize_jobs(args.summarize)
        return 0

    arms = list(ARM_IMPORTS) if args.arm == "all" else [args.arm]
    for arm in arms:
        cmd = build_harbor_command(
            arm=arm,
            model=args.model,
            dataset=args.dataset,
            n_workers=args.n_workers,
            turns_per_cycle=args.turns_per_cycle,
            wave_turns=args.wave_turns,
            max_cycles=args.max_cycles,
            include_tasks=args.include_task,
            n_tasks=args.n_tasks,
            n_samples=args.n_samples,
            n_concurrent=args.n_concurrent,
            job_prefix=args.job_prefix,
            jobs_dir=args.jobs_dir,
            dry_run=args.dry_run,
            env_file=env_file,
        )
        print(f"\n=== Running arm: {arm} ===")
        print(" ".join(cmd))
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
