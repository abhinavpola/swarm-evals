from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from swarm_evals.grpo import GRPOUpdate


def _format_others(worker_id: str, worker_ids: list[str]) -> str:
    others = [wid for wid in worker_ids if wid != worker_id]
    return ", ".join(others)


def format_experiences_block(experiences: list[str]) -> str:
    """Verbatim experience injection header from TencentCloudADP/youtu-agent (arXiv:2510.08191)."""
    if not experiences:
        return ""
    lines = "\n".join(f"[G{i}]. {exp}" for i, exp in enumerate(experiences))
    return (
        "When solving problems, you MUST first carefully read and understand "
        f"the helpful instructions and experiences:\n{lines}"
    )


def build_control_worker_prompt(
    instruction: str, worker_id: str, worker_ids: list[str]
) -> str:
    """Adapted directly from SwarmChat's official flat.toml prompts (team.md + chat.md + flat.md)."""
    others = _format_others(worker_id, worker_ids)
    return (
        f"{instruction}\n\n"
        "## Working as a team\n\n"
        f"You are {worker_id}, one of {len(worker_ids)} agents doing this task together. "
        f"The others are {others}. All of you share this workspace.\n\n"
        "Talk to the others with the `swarmchat` command. All of you are in the #general channel. "
        "You may also make new channels, send direct messages and organize yourselves however you like. "
        "Run `swarmchat --help` to see how.\n\n"
        "Work out together how to split the work.\n\n"
        "When you are done, end your turn."
    )


def build_live_grpo_initial_prompt(
    instruction: str, worker_id: str, worker_ids: list[str]
) -> str:
    """Identical initial prompt to Control so Arm 1 vs Arm 3 has zero initial prompt confounder."""
    return build_control_worker_prompt(instruction, worker_id, worker_ids)


def build_live_grpo_tail_update(update: GRPOUpdate) -> str:
    """Tail-appended Training-Free GRPO experience update (preserves KV cache prefix)."""
    exp_block = format_experiences_block(update.experiences)
    if not exp_block:
        return "Continue working on the task. When you are done, end your turn."
    return f"{exp_block}\n\nContinue working on the task. When you are done, end your turn."


def build_wave_worker_prompt(
    instruction: str, prior_update: GRPOUpdate | None
) -> str:
    """I.I.D. worker prompt matching Training-Free GRPO (arXiv:2510.08191): task + experiences."""
    if prior_update is None or not prior_update.experiences:
        return instruction
    exp_block = format_experiences_block(prior_update.experiences)
    return f"{instruction}\n\n{exp_block}"
