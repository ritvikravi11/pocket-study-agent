import json
import os
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


CHAT_MODEL = "qwen2.5-1.5b"
CHAT_PORT = 18080
EMBEDDING_PORT = 18081
CHAT_URL = f"http://127.0.0.1:{CHAT_PORT}"
EMBEDDING_URL = f"http://127.0.0.1:{EMBEDDING_PORT}"
EMBEDDING_DIMENSIONS = 384


class LocalModelError(Exception):
    """The local model could not complete the requested operation."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file, code, message, headers, new_url):
        return None


LOCAL_CONNECTION = build_opener(ProxyHandler({}), NoRedirect())


def local_mode():
    return os.getenv("STUDY_AI_PROVIDER", "").strip().casefold() == "local"


def hybrid_mode():
    return os.getenv("STUDY_AI_PROVIDER", "").strip().casefold() == "hybrid"


def post_json(url, payload):
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with LOCAL_CONNECTION.open(request, timeout=120) as reply:
        return json.load(reply)


def chat_messages(instructions, inputs):
    messages = [{"role": "system", "content": instructions}]
    if isinstance(inputs, str):
        return messages + [{"role": "user", "content": inputs}]

    for item in inputs:
        item_type = item.get("type")
        if item_type == "function_call":
            if messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": ""})
            messages[-1].setdefault("tool_calls", []).append({
                "id": item["call_id"],
                "type": "function",
                "function": {"name": item["name"], "arguments": item["arguments"]},
            })
        elif item_type == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})
        elif item_type == "message":
            text = "\n".join(part["text"] for part in item["content"] if part["type"] == "output_text")
            messages.append({"role": item["role"], "content": text})
        elif "role" in item:
            messages.append({"role": item["role"], "content": item["content"]})
    return messages


def chat_result(reply):
    try:
        choice = reply["choices"][0]
        message = choice["message"]
        output = []
        if message.get("content"):
            output.append({
                "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": message["content"]}],
            })
        for call in message.get("tool_calls", []):
            output.append({
                "type": "function_call", "call_id": call["id"],
                "name": call["function"]["name"], "arguments": call["function"]["arguments"],
            })
        return {
            "status": "incomplete" if choice["finish_reason"] == "length" else "completed",
            "output": output,
            "usage": {
                "input_tokens": reply.get("usage", {}).get("prompt_tokens", 0),
                "output_tokens": reply.get("usage", {}).get("completion_tokens", 0),
            },
        }
    except (KeyError, IndexError, TypeError) as error:
        raise LocalModelError("The local model returned an unreadable answer.") from error


def request_local(endpoint, payload):
    if endpoint == "embeddings":
        return post_json(f"{EMBEDDING_URL}/v1/embeddings", {"input": payload["input"], "model": "all-minilm"})
    if endpoint != "responses":
        raise LocalModelError("This request is unavailable in local mode.")

    tools = payload.get("tools", [])
    if any(tool["type"] != "function" for tool in tools):
        raise LocalModelError("Live web research requires Groq cloud mode. Use /research-demo in local mode.")

    request = {
        "model": CHAT_MODEL,
        "messages": chat_messages(payload["instructions"], payload["input"]),
        "max_tokens": payload["max_output_tokens"],
        "temperature": 0,
    }
    if "text" in payload:
        request["response_format"] = {"type": "json_object", "schema": payload["text"]["format"]["schema"]}
    if tools and payload.get("tool_choice") != "none":
        request["tools"] = [{
            "type": "function",
            "function": {key: tool[key] for key in ("name", "description", "parameters")},
        } for tool in tools]
    return chat_result(post_json(f"{CHAT_URL}/v1/chat/completions", request))
