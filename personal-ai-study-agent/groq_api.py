from math import isfinite
import os

from groq import APIConnectionError, APIStatusError, DefaultHttpxClient, Groq

from local_model import LocalModelError, chat_messages, chat_result


DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_EMBEDDING_MODEL = "nomic-embed-text-v1_5"
GROQ_NOMIC_MODELS = (GROQ_EMBEDDING_MODEL, "nomic-embed-text-v1.5")
BASE_URL = "https://api.groq.com/openai/v1"


class GroqError(Exception):
    """A safe error message for Groq configuration or requests."""

    def __init__(self, message, *, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def groq_mode():
    return os.getenv("STUDY_AI_PROVIDER", "").strip().casefold() in {"", "groq", "hybrid"}


def groq_model():
    return os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL


def groq_configured():
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def post_groq(endpoint, payload, timeout):
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise GroqError("Set GROQ_API_KEY in the server environment to use Groq.")
    try:
        with Groq(
            api_key=key, base_url=BASE_URL, max_retries=0, timeout=timeout,
            http_client=DefaultHttpxClient(follow_redirects=False, timeout=timeout),
        ) as client:
            reply = client.post(f"/{endpoint}", body=payload, cast_to=object)
        if not isinstance(reply, dict):
            raise GroqError("Groq returned an unreadable response.")
        return reply
    except APIStatusError as error:
        status = error.status_code
        if status == 403 and error.response.content[:128].strip().lower() == b"error code: 1010":
            raise GroqError(
                "Cloudflare blocked the connection to Groq (HTTP 403, error 1010). "
                "Check with Groq support or the network administrator."
            ) from None
        if status == 401:
            raise GroqError("Groq did not accept GROQ_API_KEY (HTTP 401). Check the key in this shell.") from None
        if status == 404 and endpoint == "embeddings":
            response = error.body
            if isinstance(response, dict) and response.get("code") in ("model_not_found", "model_decommissioned"):
                raise GroqError("Groq could not find this Nomic model for the current project (HTTP 404).",
                                status_code=status) from None
            raise GroqError("Groq returned HTTP 404 for the embeddings request.", status_code=status) from None
        raise GroqError(f"Groq could not complete the request (HTTP {status}).") from None
    except APIConnectionError:
        raise GroqError("The Groq API could not be reached. Try again shortly.") from None


def request_groq(endpoint, payload, timeout=30):
    if endpoint == "embeddings":
        prefix = "search_query" if payload.get("query") else "search_document"
        return post_groq("embeddings", {
            "model": payload["model"],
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


def nomic_dimensions(model, timeout):
    reply = post_groq("embeddings", {
        "model": model,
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


def verify_groq_embeddings(timeout=30):
    """Return the model ID and vector size after a synthetic account check."""
    for model in GROQ_NOMIC_MODELS:
        try:
            return model, nomic_dimensions(model, timeout)
        except GroqError as error:
            if error.status_code != 404:
                raise
    raise GroqError(
        "Groq returned HTTP 404 for both documented Nomic model IDs. "
        "Check embeddings availability for this Groq project."
    )


def probe_groq_embeddings(timeout=30):
    return verify_groq_embeddings(timeout)[1]


if __name__ == "__main__":
    failed = False
    try:
        post_groq("chat/completions", {
            "model": groq_model(),
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_completion_tokens": 64,
        }, 30)
        print("Groq chat: OK")
    except GroqError as error:
        print(f"Groq chat: {error}")
        failed = True
    try:
        model, dimensions = verify_groq_embeddings()
        print(f"Groq embeddings: {model}, {dimensions} dimensions")
    except GroqError as error:
        print(f"Groq embeddings: {error}")
        failed = True
    raise SystemExit(int(failed))
