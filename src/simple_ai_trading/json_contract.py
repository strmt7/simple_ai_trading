"""Shared strict JSON decoding for persisted local operator evidence."""

from __future__ import annotations

import json
import math


def unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Decode a JSON object without discarding repeated field names.

    Args:
        pairs: Decoded keys and values in the original source order.

    Returns:
        The object with all unique fields retained in source order.

    Raises:
        ValueError: The source object contains a duplicate field.
    """
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("JSON object contains duplicate fields")
    return fields


def _finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("JSON number is outside the finite float range")
    return parsed


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON numeric constant: {value}")


def decode_strict_json(document: str) -> object:
    """Decode local JSON without silently accepting ambiguous or nonfinite data.

    Args:
        document: JSON text already decoded using the caller's encoding policy.

    Returns:
        A JSON value retaining exact integer counts and unique object fields.

    Raises:
        ValueError: The input is malformed, duplicates a field or contains a
            nonstandard or nonrepresentable numeric value.
        RecursionError: The input exceeds the parser's nesting capacity.
    """
    return json.loads(
        document,
        object_pairs_hook=unique_json_object,
        parse_float=_finite_json_float,
        parse_constant=_reject_json_constant,
    )
