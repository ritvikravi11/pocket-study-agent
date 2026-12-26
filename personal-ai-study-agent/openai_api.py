from groq_api import GroqError, groq_mode, request_groq
from local_model import hybrid_mode, local_mode, request_local


def request_json(endpoint, payload, api_key, timeout=30):
    if local_mode() or (hybrid_mode() and endpoint == "embeddings"):
        return request_local(endpoint, payload)
    if groq_mode():
        return request_groq(endpoint, payload, timeout)
    raise GroqError("Set STUDY_AI_PROVIDER to groq, hybrid, or local.")


def get_answer_text(response):
    parts = []
    for item in response.get("output", []):
        if item["type"] != "message":
            continue

        for content in item["content"]:
            if content["type"] == "output_text":
                parts.append(content["text"])
            elif content["type"] == "refusal":
                parts.append(content["refusal"])

    return "\n".join(parts).strip()
