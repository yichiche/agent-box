#!/usr/bin/env python3

import json
import os
import re
import sys
import urllib.request


DEFAULT_MODELS_URL = "https://llm-api.amd.com/OpenAI/models"
MODEL_PATTERN = re.compile(
    r"^gpt-(?P<major>\d+)(?:\.(?P<minor>\d+))?(?:-(?P<variant>[a-z][a-z0-9-]*))?$",
    re.IGNORECASE,
)
EXCLUDED_VARIANTS = {"chat", "codex", "mini", "nano", "realtime"}
VARIANT_PRIORITY = {None: 1, "luna": 2, "terra": 3, "sol": 4, "astra": 5}


def select_latest_model(model_ids):
    candidates = []
    for model_id in model_ids:
        match = MODEL_PATTERN.fullmatch(model_id)
        if not match:
            continue
        variant = match.group("variant")
        normalized_variant = variant.lower() if variant else None
        if normalized_variant and normalized_variant.split("-", 1)[0] in EXCLUDED_VARIANTS:
            continue
        candidates.append(
            (
                int(match.group("major")),
                int(match.group("minor") or 0),
                VARIANT_PRIORITY.get(normalized_variant, 0),
                model_id,
            )
        )
    if not candidates:
        raise ValueError("gateway returned no supported full GPT models")
    return max(candidates)[-1]


def fetch_model_ids(url, api_key):
    request = urllib.request.Request(
        url,
        headers={"Ocp-Apim-Subscription-Key": api_key},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    rows = payload.get("data", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("gateway models response is not a list")
    return [row.get("id") for row in rows if isinstance(row, dict) and row.get("id")]


def main():
    override = os.environ.get("CODEX_MODEL")
    if override:
        print(override)
        return

    api_key = os.environ.get("GATEWAY_KEY")
    fallback = os.environ.get("CODEX_CURRENT_MODEL")
    if not api_key:
        raise SystemExit("GATEWAY_KEY is required to discover the latest Codex model")

    try:
        model_ids = fetch_model_ids(
            os.environ.get("CODEX_MODELS_URL", DEFAULT_MODELS_URL), api_key
        )
        print(select_latest_model(model_ids))
    except Exception as error:
        if fallback:
            print(
                f"[codex] Model discovery failed; keeping {fallback}: {error}",
                file=sys.stderr,
            )
            print(fallback)
            return
        raise SystemExit(f"[codex] Model discovery failed: {error}") from error


if __name__ == "__main__":
    main()
