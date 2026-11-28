"""Lenient JSON extraction for models/servers without constrained decoding."""

from __future__ import annotations

import json
from typing import Any


class JSONExtractError(ValueError):
    pass


def extract_json(text: str) -> Any:
    """Parse the first JSON object in `text`.

    Handles: bare JSON, ```json fences, and prose before/after the object.
    Raises JSONExtractError if nothing parses.
    """
    if text is None:
        raise JSONExtractError("empty response")
    s = text.strip()
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        pass

    # Strip a fenced block if present.
    if "```" in s:
        parts = s.split("```")
        for chunk in parts[1::2]:
            body = chunk.split("\n", 1)[1] if "\n" in chunk else chunk
            if chunk.lstrip().startswith("{"):
                body = chunk
            try:
                return json.loads(body.strip())
            except (json.JSONDecodeError, ValueError):
                continue

    # Scan for the first balanced {...} that parses.
    decoder = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(s[i:])
                return obj
            except (json.JSONDecodeError, ValueError):
                continue
    raise JSONExtractError(f"no JSON object found in: {s[:200]!r}")
