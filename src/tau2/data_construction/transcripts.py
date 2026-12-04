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


def save_generation(result: dict, output: Path) -> None:
    """Save raw JSON and a sibling TXT containing dialogue only, without overwrites."""
    output = Path(output)
    transcript = output.with_suffix(".txt")
    if output == transcript:
        raise ValueError("JSON output must not use the .txt extension")
    if output.exists() or transcript.exists():
        raise FileExistsError("JSON or TXT already exists; choose a new output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    transcript.write_text(render_conversation(result), encoding="utf-8")
