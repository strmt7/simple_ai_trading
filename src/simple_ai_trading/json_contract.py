"""Shared strict JSON decoding for persisted local operator evidence."""

from __future__ import annotations

import hashlib
import json
import math
import re


_LOWERCASE_SHA256 = re.compile(r"[0-9a-f]{64}")


def _is_native_sha256(value: object) -> bool:
    """Identify an exact native lowercase SHA-256 hexadecimal digest.

    Args:
        value: Candidate digest without normalization or coercion.

    Returns:
        Whether the value is a native 64-character lowercase hex string.
    """
    return type(value) is str and _LOWERCASE_SHA256.fullmatch(value) is not None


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
    """Decode a JSON floating token within native finite binary64 bounds.

    Args:
        value: Decoded JSON numeric token text.

    Returns:
        Native finite float.

    Raises:
        ValueError: The numeric token is invalid or not finite.
    """
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("JSON number is outside the finite float range")
    return parsed


def _reject_json_constant(value: str) -> None:
    """Reject nonstandard nonfinite JSON numeric tokens.

    Args:
        value: Nonstandard numeric constant supplied by the parser.

    Raises:
        ValueError: Always, because the token is not strict JSON.
    """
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


def canonical_json_text(value: object) -> str:
    """Serialize JSON evidence with the repository's canonical ASCII settings.

    Args:
        value: JSON-serializable value with finite numeric fields.

    Returns:
        Compact ASCII JSON text with object keys sorted and exact array ordering.

    Raises:
        TypeError: A value or key cannot be serialized or sorted.
        ValueError: Nonfinite numbers or circular references are present.
    """
    return json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False
    )


def canonical_json_sha256(value: object) -> str:
    """Hash the exact canonical JSON text encoded as ASCII.

    Args:
        value: JSON-serializable finite evidence to bind.

    Returns:
        Lowercase SHA-256 hex digest of its canonical ASCII JSON bytes.

    Raises:
        TypeError: The value cannot be represented as canonical JSON.
        ValueError: Nonfinite numbers or circular references are present.
    """
    return hashlib.sha256(canonical_json_text(value).encode("ascii")).hexdigest()
