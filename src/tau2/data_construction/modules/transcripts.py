"""Persist generation artifacts and readable, complete API conversations."""

import json
from pathlib import Path


def render_conversation(result: dict) -> str:
    """Render all calls in order using the benchmark's numbered role labels."""
    lines = []
    index = 0
    for call in result.get("api_calls", []):
        messages = list(call["request"].get("messages", []))
        messages.extend(
            choice["message"] for choice in call["response"].get("choices", [])
        )
        for message in messages:
            lines.append(f"[{index:03d}] {message.get('role', 'assistant')}")
            content = message.get("content")
            if content is not None:
                lines.append(
                    content
                    if isinstance(content, str)
                    else json.dumps(content, ensure_ascii=False, indent=2)
                )
            for tool_call in message.get("tool_calls") or []:
                lines.append("Tool call: " + json.dumps(tool_call, ensure_ascii=False))
            lines.append("")
            index += 1
    return "\n".join(lines)


def render_critics(result: dict) -> str:
    """Render structured critic judgments as a compact human-readable report."""
    critics = result.get("critics")
    if not critics:
        return ""
    overall_verdict = critics.get("overall_verdict")
    if overall_verdict is None:
        overall_verdict = "aligned" if critics.get("all_aligned") else "misaligned"
    lines = [f"overall_verdict: {overall_verdict}", ""]
    for name, judgment in critics.items():
        if name in {"overall_verdict", "all_aligned"}:
            continue
        verdict = judgment.get("verdict")
        if verdict is None:
            verdict = "aligned" if judgment.get("aligned") else "misaligned"
        lines.extend(
            [
                f"[{name}]",
                f"verdict: {verdict}",
                "rationale:",
                judgment["rationale"],
                "evidence:",
            ]
        )
        lines.extend(f"- {item}" for item in judgment.get("evidence", []))
        if not judgment.get("evidence"):
            lines.append("- (none)")
        lines.append("mismatches:")
        lines.extend(f"- {item}" for item in judgment.get("mismatches", []))
        if not judgment.get("mismatches"):
            lines.append("- (none)")
        lines.append("")
    return "\n".join(lines)


def save_generation(result: dict, output: Path) -> None:
    """Save JSON, dialogue TXT, and an optional critic TXT without overwrites."""
    output = Path(output)
    transcript = output.with_suffix(".txt")
    critic_transcript = output.with_suffix(".critics.txt")
    if output == transcript:
        raise ValueError("JSON output must not use the .txt extension")
    targets = [output, transcript]
    if result.get("critics"):
        targets.append(critic_transcript)
    if any(path.exists() for path in targets):
        raise FileExistsError(
            "JSON, conversation TXT, or critic TXT already exists; choose a new output path"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    transcript.write_text(render_conversation(result), encoding="utf-8")
    if result.get("critics"):
        critic_transcript.write_text(render_critics(result), encoding="utf-8")
