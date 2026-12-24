"""Offline robots evaluation for a single crawler identity."""

import re
from enum import StrEnum
from string import ascii_letters, digits
from urllib.parse import quote


class RobotsState(StrEnum):
    """Classified response from a trusted retrieval boundary."""

    ABSENT = "absent"
    UNREACHABLE = "unreachable"
    FORBIDDEN = "forbidden"
    LIMITED = "limited"
    INVALID = "invalid"


def _normalize(value: str) -> str:
    """Compare escaped reserved octets literally and decode unreserved ASCII."""

    def replace(match: re.Match[str]) -> str:
        char = chr(int(match[0][1:], 16))
        return char if char in ascii_letters + digits + "-._~" else match[0].upper()

    return re.sub(r"%[a-fA-F0-9]{2}", replace, quote(value, safe="/:?@!$&'()*+,;=%"))


def _matches(pattern: str, path: str) -> bool:
    """Match anchored literal segments without regex backtracking."""
    parts = pattern.removesuffix("$").split("*")
    if not path.startswith(parts[0]):
        return False
    offset = len(parts[0])
    for part in parts[1:-1]:
        found = path.find(part, offset)
        if found < 0:
            return False
        offset = found + len(part)
    if len(parts) == 1:
        return not pattern.endswith("$") or path == parts[0]
    if pattern.endswith("$"):
        return path[offset:].endswith(parts[-1])
    return parts[-1] in path[offset:]


def _groups(body: str) -> list[tuple[set[str], list[tuple[str, bool]]]]:
    groups: list[tuple[set[str], list[tuple[str, bool]]]] = []
    agents: set[str] = set()
    rules: list[tuple[str, bool]] = []
    for raw in body.removeprefix("\ufeff").splitlines():
        name, sep, value = raw.partition("#")[0].partition(":")
        key = name.strip().lower()
        value = value.strip()
        if not key:
            continue
        if not sep:
            raise ValueError
        if key == "user-agent":
            if rules:
                agents, rules = set(), []
            if not agents:
                groups.append((agents, rules))
            if value != "*" and not re.fullmatch("[a-zA-Z_-]+", value):
                raise ValueError
            agents.add(value.lower())
        elif key in {"allow", "disallow"}:
            if not agents or (value and not value.startswith("/")):
                raise ValueError
            rules.append((value, key == "allow"))
    return groups


def permits(body: str, agent: str, target: str) -> bool:
    """Merge exact groups, fall back to wildcard and prefer Allow on ties."""
    groups = _groups(body)
    if not groups:
        raise ValueError
    token = agent.lower() if any(agent.lower() in names for names, _ in groups) else "*"
    path = _normalize(target)
    matches = [
        (len(pattern), allow)
        for names, rules in groups
        if token in names
        for raw, allow in rules
        if raw and _matches(pattern := _normalize(raw), path)
    ]
    return max(matches, default=(0, True))[1]
