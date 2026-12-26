import json
from math import isfinite
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from local_model import LocalModelError, NoRedirect, chat_messages, chat_result


DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_EMBEDDING_MODEL = "nomic-embed-text-v1_5"
BASE_URL = "https://api.groq.com/openai/v1"
GROQ_CONNECTION = build_opener(NoRedirect())


class GroqError(Exception):
    """A safe error message for Groq configuration or requests."""


def groq_mode():
    return (os.getenv("STUDY_AI_PROVIDER", "").strip().casefold() or "groq") == "groq"


def groq_model():
    return os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL


def groq_configured():
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def post_groq(endpoint, payload, timeout):
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise GroqError("Set GROQ_API_KEY in the server environment to use Groq.")
    request = Request(
        f"{BASE_URL}/{endpoint}", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    request.add_unredirected_header("Authorization", f"Bearer {key}")
    try:
        with GROQ_CONNECTION.open(request, timeout=timeout) as reply:
            return json.load(reply)
    except HTTPError as error:
        error.close()
        raise GroqError(f"Groq could not complete the request (HTTP {error.code}).") from None
    except (URLError, TimeoutError):
        raise GroqError("The Groq API could not be reached. Try again shortly.") from None
    except (ValueError, UnicodeError):
        raise GroqError("Groq returned an unreadable response.") from None


def request_groq(endpoint, payload, timeout=30):
    if endpoint == "embeddings":
        prefix = "search_query" if payload.get("query") else "search_document"
        return post_groq("embeddings", {
            "model": GROQ_EMBEDDING_MODEL,
            "input": [f"{prefix}: {text}" for text in payload["input"]],
            "encoding_format": "float",
        }, timeout)
    if endpoint != "responses":
        raise GroqError("This request type is unavailable in Groq mode.")
    tools = payload.get("tools", [])
    research = len(tools) == 1 and tools[0]["type"] == "web_search"
    if not research and any(tool["type"] != "function" for tool in tools):
        raise GroqError("This tool is unavailable in Groq mode.")
    choice = payload.get("tool_choice", "auto")
    request = {
        "model": groq_model(),
        "messages": chat_messages(payload["instructions"], payload["input"]),
        "max_completion_tokens": payload["max_output_tokens"],
    }
    if request["model"].startswith("openai/gpt-oss-"):
        request["reasoning_effort"] = payload.get("reasoning", {}).get("effort", "low")
    if research:
        request["tools"] = [{"type": "browser_search"}]
        request["citation_options"] = "enabled"
    elif "text" in payload:
        schema = payload["text"]["format"]
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {key: schema[key] for key in ("name", "schema", "strict")},
        }
    elif tools and choice != "none":
        request["tools"] = [
            {"type": "function", "function": {key: tool[key] for key in ("name", "description", "parameters")}}
            for tool in tools
        ]
        request["tool_choice"] = choice
        request["parallel_tool_calls"] = False

    reply = post_groq("chat/completions", request, timeout)
    try:
        for item in reply["choices"]:
            message = item["message"]
            if message.get("tool_calls") is None:
                message["tool_calls"] = []
        result = chat_result(reply)
        if research:
            result["groq_search_message"] = reply["choices"][0]["message"]
        return result
    except (KeyError, TypeError, AttributeError, LocalModelError):
        raise GroqError("Groq returned an unreadable completion.") from None


def probe_groq_embeddings(timeout=30):
    """Check account access and vector size using synthetic text only."""
    reply = post_groq("embeddings", {
        "model": GROQ_EMBEDDING_MODEL,
        "input": ["search_document: A primary key identifies a row.", "search_query: What identifies a row?"],
        "encoding_format": "float",
    }, timeout)
    try:
        rows = sorted(reply["data"], key=lambda row: row["index"])
        vectors = [row["embedding"] for row in rows]
        dimension = len(vectors[0])
        if [row["index"] for row in rows] != [0, 1] or not dimension or any(
            len(vector) != dimension or not all(type(x) in (float, int) and isfinite(x) for x in vector)
            or not any(vector) for vector in vectors
        ):
            raise ValueError
        return dimension
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        raise GroqError("Groq returned invalid Nomic embeddings.") from None
