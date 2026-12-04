#!/usr/bin/env python3
"""Generate the native Win32 command contract header from the Python CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _escape_wide(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    escaped = escaped.replace("\r", " ").replace("\n", " ")
    return f'L"{escaped}"'


def _safe_identifier(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_") or "command"


def _join_values(values: Iterable[object]) -> str:
    return ", ".join(str(value) for value in values if str(value))


def _default_string(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    """Generate or verify the native metadata for the installed CLI parser.

    Args:
        argv: Command-line arguments, or None to read the process arguments.

    Returns:
        Zero for a successful generation or match, or one for a stale header.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the retained header matches the CLI parser",
    )
    args = parser.parse_args(argv)
    root = _repo_root()
    sys.path.insert(0, str(root / "src"))
    from simple_ai_trading.command_contract import (  # noqa: PLC0415
        command_contract_digest,
        command_specs,
        workflow_commands,
    )

    out = root / "native" / "windows" / "generated" / "command_contract.hpp"
    lines = [
        "#pragma once",
        "",
        "namespace simple_ai_trading::native_contract {",
        "",
        "inline constexpr const wchar_t* kCommandContractSha256 = "
        f"{_escape_wide(command_contract_digest())};",
        "",
        "struct CommandOptionSpec {",
        "    const wchar_t* flags;",
        "    const wchar_t* dest;",
        "    const wchar_t* choices;",
        "    const wchar_t* default_value;",
        "    const wchar_t* help;",
        "    const wchar_t* value_arity;",
        "    bool required;",
        "    bool takes_value;",
        "    bool repeatable;",
        "};",
        "",
        "struct CommandSpec {",
        "    const wchar_t* name;",
        "    const wchar_t* help;",
        "    const CommandOptionSpec* options;",
        "    int option_count;",
        "};",
        "",
        "struct WorkflowCommandSpec {",
        "    const wchar_t* page;",
        "    const wchar_t* group;",
        "    const wchar_t* command;",
        "};",
        "",
    ]
    specs = command_specs()
    for spec in specs:
        options = (*spec.options, *spec.positionals)
        if not options:
            continue
        array_name = f"kOptions_{_safe_identifier(spec.name)}"
        lines.append(f"inline constexpr CommandOptionSpec {array_name}[] = {{")
        for option in options:
            flags = _join_values(option.flags) or option.dest
            lines.append(
                "    {"
                f"{_escape_wide(flags)}, "
                f"{_escape_wide(option.dest)}, "
                f"{_escape_wide(_join_values(option.choices))}, "
                f"{_escape_wide(_default_string(option.default))}, "
                f"{_escape_wide(option.help)}, "
                f"{_escape_wide(option.value_arity)}, "
                f"{str(bool(option.required)).lower()}, "
                f"{str(bool(option.takes_value)).lower()}, "
                f"{str(bool(option.repeatable)).lower()}"
                "},"
            )
        lines.append("};")
        lines.append("")
    lines.append("inline constexpr CommandSpec kCommands[] = {")
    for spec in specs:
        option_count = len(spec.options) + len(spec.positionals)
        array_name = f"kOptions_{_safe_identifier(spec.name)}" if option_count else "nullptr"
        lines.append(f"    {{{_escape_wide(spec.name)}, {_escape_wide(spec.help)}, {array_name}, {option_count}}},")
    lines.extend([
        "};",
        "inline constexpr int kCommandCount = static_cast<int>(sizeof(kCommands) / sizeof(kCommands[0]));",
        "",
        "inline constexpr WorkflowCommandSpec kWorkflowCommands[] = {",
    ])
    for item in workflow_commands():
        lines.append(
            "    {"
            f"{_escape_wide(item.page)}, "
            f"{_escape_wide(item.group)}, "
            f"{_escape_wide(item.name)}"
            "},"
        )
    lines.extend([
        "};",
        "inline constexpr int kWorkflowCommandCount = "
        "static_cast<int>(sizeof(kWorkflowCommands) / sizeof(kWorkflowCommands[0]));",
        "",
        "} // namespace simple_ai_trading::native_contract",
        "",
    ])
    expected = "\n".join(lines)
    if args.check:
        try:
            retained = out.read_text(encoding="utf-8")
        except FileNotFoundError:
            retained = ""
        if retained != expected:
            print(
                "Native command contract is stale. Run tools/generate_windows_contract.py.",
                file=sys.stderr,
            )
            return 1
        print("Native command contract matches the CLI parser.")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(expected, encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
