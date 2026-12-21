import json
from urllib.request import Request, urlopen

from local_model import local_mode, request_local


def request_json(endpoint, payload, api_key, timeout=30):
    if local_mode():
        return request_local(endpoint, payload)
    request = Request(
        f"https://api.openai.com/v1/{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    request.add_unredirected_header("Authorization", f"Bearer {api_key}")

    with urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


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
