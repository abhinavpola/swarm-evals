from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

AGENT_OBJECTIVE = "Solve the terminal/coding task accurately and completely inside the container workspace."
LEARNING_OBJECTIVE = (
    "Identify concrete commands, file edits, root causes, and strategies that distinguish "
    "higher-progress trajectories from dead ends on this task."
)

# Adapted directly from TencentCloudADP/youtu-agent `utu/prompts/practice/experience.yaml`
# (`SINGLE_QUERY_GROUP_ADVANTAGE_SP` + `SINGLE_QUERY_GROUP_ADVANTAGE_UP`, arXiv:2510.08191).
SINGLE_QUERY_GROUP_ADVANTAGE_SP = """Your ultimate goal is to help improve the working agent's performance by extracting useful experiences from its past trajectories, which should focus on the learning objective and will be used in the future to guide the agent's behavior. The working agent and learning objective are defined as follows:
<Working Agent Objective>
{agent_objective}
</Working Agent Objective>
<Learning Objective>
{learning_objective}
</Learning Objective>

Now, your task is to review the performance of the agent across multiple trajectories, and extract high-level experiences that can guide future behavior that align with the ultimate learning objective.

<Your Input>
- Agent Input: [The specific input task provided to the working agent]
- Existing Experiences (Optional): [Current experiences from the prior cycle]
- Trajectories: Multiple parallel worker trajectories attempting the same task.
</Your Input>

<Task Instructions>
1. Evaluate each trajectory on concrete observable terminal evidence (commands run, test/build results, file edits) w.r.t. the learning objective:
  - Identify which responses are better and which are worse
  - Analyze the differences between higher-progress and lower-progress trajectories

2. For bad responses:
  - Diagnose the root causes of failure (reasoning errors, dead ends, wrong assumptions, broken commands)
  - Extract specific failure patterns to avoid

3. For good responses:
  - Identify the key success factors and effective strategies w.r.t. the learning objective
  - Document what made these approaches work well

4. Extract concise experiences (at most {num_experiences} items, each concise and directly actionable) and update/replace prior experiences as needed.
5. Select the single best worker ID (`winner_worker_id`) based on observable evidence. Only set `task_solved` to true if observable terminal output confirms all requirements are satisfied.
</Task Instructions>

Respond ONLY with a single valid JSON object matching this schema:
{{
  "good_responses": ["worker-1: brief justification"],
  "bad_responses": ["worker-2: brief justification"],
  "comparative_analysis": "Direct contrast between good and bad trajectories.",
  "winner_worker_id": "worker-1",
  "task_solved": false,
  "experiences": [
    "Experience name: Concise actionable guidance."
  ]
}}"""


@dataclass
class WorkerCycleTrace:
    worker_id: str
    cycle: int
    session_id: str | None = None
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    tool_events: list[dict[str, str]] = field(default_factory=list)
    final_text: str = ""
    errors: list[str] = field(default_factory=list)
    workspace_diff_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DistillerUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GRPOUpdate:
    cycle: int
    good_responses: list[str]
    bad_responses: list[str]
    comparative_analysis: str
    winner_worker_id: str
    task_solved: bool
    experiences: list[str]
    usage: DistillerUsage = field(default_factory=DistillerUsage)
    raw_response: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("raw_response", None)
        return data


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "... [truncated]"


def parse_opencode_jsonl(
    raw_text: str, worker_id: str, cycle: int
) -> WorkerCycleTrace:
    """Parse JSONL stdout from `opencode run --format=json` into a WorkerCycleTrace."""
    trace = WorkerCycleTrace(worker_id=worker_id, cycle=cycle)
    text_chunks: list[str] = []

    for line in raw_text.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        if not trace.session_id and event.get("sessionID"):
            trace.session_id = str(event["sessionID"])

        etype = event.get("type")
        part = event.get("part") if isinstance(event.get("part"), dict) else {}

        if etype == "step_finish":
            trace.turns += 1
            tokens = part.get("tokens") if isinstance(part.get("tokens"), dict) else {}
            cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
            in_tok = int(tokens.get("input") or 0)
            out_tok = int(tokens.get("output") or 0)
            cache_read = int(cache.get("read") or 0)
            reasoning_tok = int(tokens.get("reasoning") or 0)
            cost = float(part.get("cost") or 0.0)

            trace.input_tokens += in_tok + cache_read
            trace.output_tokens += out_tok
            trace.cached_tokens += cache_read
            trace.reasoning_tokens += reasoning_tok
            trace.cost_usd += cost

        elif etype == "text":
            txt = part.get("text")
            if isinstance(txt, str) and txt.strip():
                text_chunks.append(txt.strip())

        elif etype == "tool_use":
            tool_name = str(part.get("tool") or "unknown")
            state = part.get("state") if isinstance(part.get("state"), dict) else {}
            tool_input = state.get("input")
            tool_output = state.get("output")
            tool_error = state.get("error")

            input_str = (
                json.dumps(tool_input, ensure_ascii=False)
                if isinstance(tool_input, (dict, list))
                else str(tool_input or "")
            )
            output_str = str(
                tool_output if tool_output is not None else (tool_error or "")
            )
            trace.tool_events.append(
                {
                    "tool": tool_name,
                    "input": _truncate(input_str, 220),
                    "output": _truncate(output_str, 320),
                    "status": "error" if tool_error is not None else "ok",
                }
            )

        elif etype == "error":
            err = event.get("error")
            if isinstance(err, dict):
                data = err.get("data")
                msg = data.get("message") if isinstance(data, dict) else None
                trace.errors.append(str(msg or err.get("name") or err))
            else:
                trace.errors.append(str(err))

    trace.final_text = "\n\n".join(text_chunks[-3:]) if text_chunks else ""
    return trace


def format_worker_digest(trace: WorkerCycleTrace, max_tool_events: int = 12) -> str:
    """Create a compact evidence-focused digest of one worker's recent cycle."""
    recent_tools = trace.tool_events[-max_tool_events:]
    tool_lines = []
    for ev in recent_tools:
        status_tag = "ERR" if ev.get("status") == "error" else "OK"
        tool_lines.append(
            f"  - [{status_tag}] {ev['tool']}({ev['input']}) -> {ev['output']}"
        )
    tools_block = "\n".join(tool_lines) if tool_lines else "  - (no tool calls)"

    sections = [
        f"### {trace.worker_id} (turns={trace.turns})",
        "Recent tool calls:",
        tools_block,
    ]
    if trace.workspace_diff_summary:
        sections.append(
            f"Workspace changes vs base:\n{_truncate(trace.workspace_diff_summary, 700)}"
        )
    if trace.errors:
        sections.append("Errors: " + "; ".join(trace.errors[:3]))
    if trace.final_text:
        sections.append(f"Worker output:\n{_truncate(trace.final_text, 900)}")
    return "\n".join(sections)


def build_grpo_distiller_messages(
    task_instruction: str,
    traces: list[WorkerCycleTrace],
    cycle_num: int,
    prior_update: GRPOUpdate | None = None,
    num_experiences: int = 5,
) -> list[dict[str, str]]:
    """Build Training-Free GRPO group-advantage messages (arXiv:2510.08191)."""
    system_prompt = SINGLE_QUERY_GROUP_ADVANTAGE_SP.format(
        agent_objective=AGENT_OBJECTIVE,
        learning_objective=LEARNING_OBJECTIVE,
        num_experiences=num_experiences,
    )

    digests = "\n\n".join(format_worker_digest(t) for t in traces)
    existing_block = ""
    if prior_update is not None and prior_update.experiences:
        lines = "\n".join(
            f"[G{i}]. {exp}" for i, exp in enumerate(prior_update.experiences)
        )
        existing_block = f"\n<Existing Experiences>\n{lines}\n</Existing Experiences>\n"

    user_prompt = (
        f"<Agent Input>\n{_truncate(task_instruction, 3500)}\n</Agent Input>\n"
        f"{existing_block}\n"
        f"<Trajectories>\n{digests}\n</Trajectories>\n\n"
        f"Cycle {cycle_num}. Follow the requirements to provide your JSON output."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Could not parse JSON object from GRPO distiller response")


def _fallback_update(
    traces: list[WorkerCycleTrace],
    cycle_num: int,
    raw_text: str,
    usage: DistillerUsage,
    prior_update: GRPOUpdate | None,
) -> GRPOUpdate:
    ordered = sorted(
        traces,
        key=lambda t: (
            len([e for e in t.tool_events if e.get("status") == "ok"]),
            -len(t.errors),
        ),
        reverse=True,
    )
    winner = ordered[0].worker_id if ordered else "worker-1"
    return GRPOUpdate(
        cycle=cycle_num,
        good_responses=[],
        bad_responses=[],
        comparative_analysis="Fallback ranking (distiller JSON parse failed).",
        winner_worker_id=winner,
        task_solved=False,
        experiences=list(prior_update.experiences) if prior_update else [],
        usage=usage,
        raw_response=raw_text,
    )


def strip_openrouter_prefix(model_name: str) -> str:
    if model_name.startswith("openrouter/"):
        return model_name.removeprefix("openrouter/")
    return model_name


async def distill_grpo_advantage(
    *,
    task_instruction: str,
    traces: list[WorkerCycleTrace],
    cycle_num: int,
    model_name: str,
    api_key: str,
    prior_update: GRPOUpdate | None = None,
    num_experiences: int = 5,
    base_url: str = OPENROUTER_CHAT_URL,
    timeout_s: float = 180.0,
) -> GRPOUpdate:
    """Call OpenRouter with the same model to extract Training-Free GRPO semantic advantages."""
    messages = build_grpo_distiller_messages(
        task_instruction=task_instruction,
        traces=traces,
        cycle_num=cycle_num,
        prior_update=prior_update,
        num_experiences=num_experiences,
    )
    payload = {
        "model": strip_openrouter_prefix(model_name),
        "messages": messages,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        response = await client.post(base_url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()

    usage_raw = data.get("usage") or {}
    prompt_details = usage_raw.get("prompt_tokens_details") or {}
    usage = DistillerUsage(
        prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
        completion_tokens=int(usage_raw.get("completion_tokens") or 0),
        cached_tokens=int(prompt_details.get("cached_tokens") or 0),
        cost_usd=float(usage_raw.get("cost") or 0.0),
    )

    choices = data.get("choices") or []
    raw_content = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        raw_content = str(msg.get("content") or "")

    valid_ids = {t.worker_id for t in traces}
    try:
        parsed = _extract_json_object(raw_content)
    except ValueError:
        return _fallback_update(traces, cycle_num, raw_content, usage, prior_update)

    winner = str(parsed.get("winner_worker_id") or "")
    if winner not in valid_ids:
        winner = traces[0].worker_id if traces else "worker-1"

    return GRPOUpdate(
        cycle=cycle_num,
        good_responses=[str(x) for x in (parsed.get("good_responses") or [])],
        bad_responses=[str(x) for x in (parsed.get("bad_responses") or [])],
        comparative_analysis=str(parsed.get("comparative_analysis") or ""),
        winner_worker_id=winner,
        task_solved=bool(parsed.get("task_solved", False)),
        experiences=[str(x) for x in (parsed.get("experiences") or [])],
        usage=usage,
        raw_response=raw_content,
    )
