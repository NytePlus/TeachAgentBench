"""Shared audited DeepSeek client for all data-construction generators."""

import json
import os

import httpx

DEFAULT_DATA_CONSTRUCTION_MODEL = "deepseek-v4-pro"


class DeepSeekClient:
    """Small text/JSON client with credential-free request and response audit."""

    def __init__(
        self,
        api_key=None,
        model=DEFAULT_DATA_CONSTRUCTION_MODEL,
        client=None,
    ):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("Set DEEPSEEK_API_KEY")
        self.model = model
        self.client = client or httpx.Client(timeout=180)
        self.calls = []

    def complete(self, messages, schema=None, *, max_tokens=4096):
        """Validate output and reject truncated responses rather than using them."""
        audited_messages = [dict(message) for message in messages]
        if schema is not None:
            contract = json.dumps(
                schema.model_json_schema(), ensure_ascii=False, separators=(",", ":")
            )
            schema_instruction = (
                "The following JSON Schema is authoritative. Use exactly its field "
                "names and shapes, include every required field, omit every undeclared "
                "field, and return no Markdown or prose outside the JSON object:\n"
                + contract
            )
            if audited_messages and audited_messages[0].get("role") == "system":
                audited_messages[0]["content"] = (
                    audited_messages[0]["content"] + " " + schema_instruction
                )
            else:
                audited_messages.insert(
                    0, {"role": "system", "content": schema_instruction}
                )
        payload = {
            "model": self.model,
            "messages": audited_messages,
            "temperature": 0.7,
            "max_tokens": max_tokens,
            "thinking": {"type": "disabled"},
        }
        if schema is not None:
            payload["response_format"] = {"type": "json_object"}
        response = self.client.post(
            "https://api.deepseek.com/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
        )
        response.raise_for_status()
        raw = response.json()
        self.calls.append({"request": payload, "response": raw})
        choice = raw["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError(f"Incomplete provider response: {choice['finish_reason']}")
        content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Provider returned empty text")
        return schema.model_validate_json(content) if schema is not None else content

    def gather_with_tools(
        self,
        messages,
        *,
        tools,
        execute_tool,
        max_rounds=16,
    ):
        """Let the model inspect data through tools and return the full transcript."""
        transcript = [dict(message) for message in messages]
        observed_calls = []
        for _ in range(max_rounds):
            payload = {
                "model": self.model,
                "messages": transcript,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.7,
                "max_tokens": 4096,
                "thinking": {"type": "disabled"},
            }
            response = self.client.post(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            response.raise_for_status()
            raw = response.json()
            self.calls.append({"request": payload, "response": raw})
            choice = raw["choices"][0]
            message = choice["message"]
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                transcript.append(
                    {
                        "role": "assistant",
                        "content": message.get("content"),
                        "tool_calls": tool_calls,
                    }
                )
                for tool_call in tool_calls:
                    function = tool_call["function"]
                    name = function["name"]
                    arguments = json.loads(function.get("arguments") or "{}")
                    result = execute_tool(name, arguments)
                    observed_calls.append({"name": name, "arguments": arguments})
                    transcript.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                continue
            if choice["finish_reason"] != "stop":
                raise ValueError(
                    f"Incomplete provider response: {choice['finish_reason']}"
                )
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Provider ended tool research without a summary")
            transcript.append({"role": "assistant", "content": content})
            return transcript, observed_calls
        raise ValueError("Student-model tool research exceeded max_rounds")
