"""Minimal LangChain chat model that calls the Gemini REST API directly.

Why: Gemini 3 models return a thought_signature with every function call and require it
to be sent back on the next turn. This wrapper stores the model's raw response parts on
each AIMessage and replays them unchanged, so the signatures survive the agent loop.

Milestone II additions: an output-token cap, optional JSON mode (for the Critic),
thought summaries for the trace, token counts for cost reporting, and no pointless
retries once the daily free-tier quota is used up.
"""
import json
import time
import uuid
from typing import Any, List

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRY_CODES = {429, 500, 502, 503, 504}


class GeminiChat(BaseChatModel):
    model: str
    api_key: str
    max_retries: int = 5
    timeout: int = 180
    max_output_tokens: int = 8192   # cost cap per model call
    json_mode: bool = False         # ask Gemini for a JSON response (Critic)
    include_thoughts: bool = True   # return short thought summaries for the trace
    tool_decls: List[dict] = []

    @property
    def _llm_type(self) -> str:
        return "gemini-rest"

    def bind_tools(self, tools, **kwargs):
        decls = []
        for t in tools:
            fn = convert_to_openai_tool(t)["function"]
            decls.append({"name": fn["name"], "description": fn.get("description", ""),
                          "parametersJsonSchema": fn.get("parameters", {"type": "object", "properties": {}})})
        return self.model_copy(update={"tool_decls": decls})

    @staticmethod
    def _text(content: Any) -> str:
        if isinstance(content, str):
            return content
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content or [])

    def _to_contents(self, messages: List[BaseMessage]):
        system, contents = None, []

        def add(role, parts):
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": list(parts)})

        for m in messages:
            if isinstance(m, SystemMessage):
                system = {"parts": [{"text": self._text(m.content)}]}
            elif isinstance(m, HumanMessage):
                add("user", [{"text": self._text(m.content)}])
            elif isinstance(m, AIMessage):
                raw = m.additional_kwargs.get("gemini_parts")
                if raw:
                    add("model", raw)
                else:
                    parts = [{"text": self._text(m.content)}] if self._text(m.content) else []
                    parts += [{"functionCall": {"name": tc["name"], "args": tc["args"]}} for tc in m.tool_calls]
                    add("model", parts)
            elif isinstance(m, ToolMessage):
                add("user", [{"functionResponse": {"name": m.name,
                                                   "response": {"result": self._text(m.content)}}}])
        return system, contents

    def _post(self, body: dict) -> dict:
        url = API.format(model=self.model)
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        for attempt in range(self.max_retries + 1):
            r = requests.post(url, headers=headers, data=json.dumps(body), timeout=self.timeout)
            if r.status_code == 200:
                return r.json()
            daily = r.status_code == 429 and ("PerDay" in r.text or "per day" in r.text.lower())
            if r.status_code in RETRY_CODES and attempt < self.max_retries and not daily:
                wait = min(2 ** (attempt + 1), 30)
                print(f"  (Gemini returned {r.status_code}, retrying in {wait}s)")
                time.sleep(wait)
                continue
            raise RuntimeError(f"Gemini API error {r.status_code}: {r.text[:600]}")
        raise RuntimeError("Gemini API: out of retries")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        system, contents = self._to_contents(messages)
        gen = {"maxOutputTokens": self.max_output_tokens}
        if self.json_mode:
            gen["responseMimeType"] = "application/json"
        if self.include_thoughts:
            gen["thinkingConfig"] = {"includeThoughts": True}
        body = {"contents": contents, "generationConfig": gen}
        if system:
            body["systemInstruction"] = system
        if self.tool_decls:
            body["tools"] = [{"functionDeclarations": self.tool_decls}]
        data = self._post(body)
        cands = data.get("candidates") or []
        if not cands:
            raise RuntimeError(f"Gemini returned no candidates: {json.dumps(data)[:600]}")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
        thoughts = " ".join(p.get("text", "").strip() for p in parts if p.get("thought") and p.get("text"))
        calls = [{"name": p["functionCall"]["name"], "args": p["functionCall"].get("args") or {},
                  "id": "call_" + uuid.uuid4().hex[:12], "type": "tool_call"}
                 for p in parts if "functionCall" in p]
        usage = data.get("usageMetadata") or {}
        msg = AIMessage(content=text, tool_calls=calls,
                        additional_kwargs={"gemini_parts": parts, "thought_summary": thoughts},
                        response_metadata={"usage": {"input": usage.get("promptTokenCount", 0),
                                                     "output": usage.get("candidatesTokenCount", 0)
                                                     + usage.get("thoughtsTokenCount", 0)},
                                           "finish_reason": cands[0].get("finishReason", "")})
        return ChatResult(generations=[ChatGeneration(message=msg)])
