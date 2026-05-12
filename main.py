import json
import sys
from typing import Any
from urllib import error, request

from config import build_payload, get_model_profile, load_config


def chat_completion(
    prompt: str,
    *,
    endpoint: str,
    api_token: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_token}",
        },
        method="POST",
    )

    try:
        with request.urlopen(req) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Request failed with HTTP {exc.code}: {details}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Unable to reach {endpoint}: {exc.reason}") from exc


def extract_message(response_json: dict[str, Any]) -> str:
    try:
        return response_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected response format: {response_json}") from exc


def main() -> int:
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Say hello"
    model_alias = sys.argv[2] if len(sys.argv) > 2 else None
    config = load_config()
    model_profile = get_model_profile(config, model_alias)

    response_json = chat_completion(
        prompt,
        endpoint=str(config.api.endpoint),
        api_token=config.api.api_token,
        payload=build_payload(model_profile, prompt),
    )
    print(extract_message(response_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
