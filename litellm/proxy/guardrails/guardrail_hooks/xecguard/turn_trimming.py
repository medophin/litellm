import re
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from itertools import accumulate, pairwise
from re import Pattern
from typing import Final

_STRIPPED_ROLE: Final = "user"
_MAX_ATTRIBUTE_CHARS: Final = 200

SYSTEM_REMINDER_TAGS: Final = ("system-reminder",)
HARNESS_TAGS: Final = (
    "command-name",
    "command-message",
    "command-args",
    "local-command-stdout",
    "local-command-caveat",
    "agent-message",
    "cross-session-message",
    "ide_opened_file",
    "ide_selection",
    "bash-input",
    "bash-stdout",
    "bash-stderr",
    "tools-used-before-summary",
)


@cache
def _tag_pattern(tag: str) -> Pattern[str]:
    name: Final = re.escape(tag)
    opening: Final = rf"(?P<open><{name}(?:\s[^<>]{{0,{_MAX_ATTRIBUTE_CHARS}}})?>)"
    closing: Final = rf"(?P<close></{name}>)"
    return re.compile(f"{opening}|{closing}", re.IGNORECASE | re.ASCII)


def _tag_spans(text: str, tag: str) -> Iterator[tuple[int, int]]:
    return (
        (first.start(), second.end())
        for first, second in pairwise(_tag_pattern(tag).finditer(text))
        if first.lastgroup == "open" and second.lastgroup == "close"
    )


def remove_tag_blocks(text: str, tags: Sequence[str]) -> str:
    spans: Final = tuple(sorted(span for tag in tags for span in _tag_spans(text, tag)))
    if not spans:
        return text
    keep_from: Final = (0, *accumulate((end for _, end in spans), max))
    keep_to: Final = (*(start for start, _ in spans), len(text))
    return "".join(text[begin:stop] for begin, stop in zip(keep_from, keep_to, strict=True)).strip()


def _stripped_turn(turn: Mapping[str, object], tags: Sequence[str]) -> Mapping[str, object]:
    content: Final = turn.get("content")
    if turn.get("role") != _STRIPPED_ROLE or not isinstance(content, str):
        return turn
    return {**turn, "content": remove_tag_blocks(content, tags)}


def _is_emptied_by_stripping(stripped: Mapping[str, object], original: Mapping[str, object]) -> bool:
    return stripped.get("role") == _STRIPPED_ROLE and not stripped.get("content") and bool(original.get("content"))


def strip_tags_from_turns(turns: Sequence[Mapping[str, object]], tags: Sequence[str]) -> list[dict[str, object]]:
    stripped: Final = [_stripped_turn(turn, tags) for turn in turns]
    kept: Final = [
        turn for turn, original in zip(stripped, turns, strict=True) if not _is_emptied_by_stripping(turn, original)
    ]
    has_user_text: Final = any(turn.get("role") == _STRIPPED_ROLE and turn.get("content") for turn in kept)
    return [dict(turn) for turn in (kept if has_user_text else turns)]
