"""Lenient parsing of the story-turn contract.

The contract: models must reply with exactly
    {"narrative": "...", "choices": ["..."], "changes": [{"op": ...}]}
Streaming UI needs narrative text BEFORE the JSON is complete, so this
parser extracts the narrative string incrementally (handling JSON string
escapes) and does a strict-then-lenient final parse for the choices.
Anything unparseable degrades to "whole text is narrative" — the player
never sees a hard error because the model rambled.

`changes` is deliberately never salvaged by regex. A half-read proposal
could move items on the strength of a fragment, and narrative text is not
permission to touch state: clean JSON or no changes at all.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

MAX_CHOICES = 5
MAX_PROPOSALS = 20  # guard rail only; the rules validator owns the real per-turn cap

_NARR_RE = re.compile(
    r'"(?:narrative|narration|narr)"\s*:\s*"((?:[^"\\]|\\.)*)"', re.DOTALL
)
_CHOICES_RE = re.compile(r'"choices"\s*:\s*\[(.*?)\]', re.DOTALL)
_STR_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')


@dataclass
class ParsedTurn:
    narrative: str
    choices: list[str] = field(default_factory=list)
    valid_json: bool = False
    changes: list = field(default_factory=list)


def _clean_choices(items: list) -> list[str]:
    out: list[str] = []
    for it in items:
        if isinstance(it, str):
            s = it.strip()
            if s:
                out.append(s)
    return out[:MAX_CHOICES]


def _clean_changes(value) -> list:
    """Keep object-shaped proposals only, in order, capped.

    Shapes are validated, contents are not: what an op means is the rules
    validator's job, and it must see the proposal untouched to audit it.
    """
    if not isinstance(value, list):
        return []
    return [c for c in value if isinstance(c, dict)][:MAX_PROPOSALS]


class NarrativeStreamParser:
    """feed() returns narrative text to show now; finish() parses the rest."""

    SEEK = 0
    IN = 1
    DONE = 2

    def __init__(self) -> None:
        self._state = self.SEEK
        self._buf = ""  # pre-narrative lookahead buffer
        self._esc = ""  # pending escape sequence
        self._chars = 0

    def feed(self, chunk: str) -> str:
        if self._state == self.DONE or not chunk:
            return ""
        out: list[str] = []

        if self._state == self.SEEK:
            self._buf += chunk
            # find "narrative" … : … opening quote
            key = self._buf.find('"narrative"')
            if key == -1:
                if len(self._buf) > 64:
                    self._buf = self._buf[-32:]  # keep overlap for split keys
                return ""
            colon = self._buf.find(":", key)
            if colon == -1:
                return ""
            quote = self._buf.find('"', colon)
            if quote == -1:
                return ""
            chunk = self._buf[quote + 1 :]
            self._buf = ""
            self._state = self.IN

        i = 0
        while i < len(chunk):
            ch = chunk[i]
            if self._esc:
                self._esc += ch
                if self._esc.startswith("\\u"):
                    done = len(self._esc) == 6
                else:
                    done = len(self._esc) == 2
                if done:
                    try:
                        out.append(json.loads(f'"{self._esc}"'))
                    except json.JSONDecodeError:
                        out.append(self._esc)
                    self._esc = ""
                i += 1
                continue
            if ch == "\\":
                self._esc = "\\"
                i += 1
                continue
            if ch == '"':
                self._state = self.DONE
                break
            out.append(ch)
            self._chars += 1
            i += 1
        return "".join(out)

    def finish(self, full_text: str) -> ParsedTurn:
        # 1) strict JSON
        try:
            candidate = full_text.strip()
            start = candidate.find("{")
            end = candidate.rfind("}")
            if start != -1 and end > start:
                obj = json.loads(candidate[start : end + 1])
            else:
                obj = json.loads(candidate)
            if isinstance(obj, dict):
                # Small models occasionally typo the key (narr/narration);
                # accept the near-misses rather than forcing a repair round.
                for key in ("narrative", "narration", "narr"):
                    if isinstance(obj.get(key), str):
                        return ParsedTurn(
                            narrative=obj[key],
                            choices=_clean_choices(obj.get("choices") or []),
                            valid_json=True,
                            changes=_clean_changes(obj.get("changes")),
                        )
        except (json.JSONDecodeError, ValueError):
            pass
        # 2) regex salvage — narrative and choices are worth reconstructing,
        #    state changes are not (see module docstring).
        m = _NARR_RE.search(full_text)
        if m:
            try:
                narrative = json.loads(f'"{m.group(1)}"')
            except json.JSONDecodeError:
                narrative = m.group(1)
            choices: list[str] = []
            cm = _CHOICES_RE.search(full_text)
            if cm:
                choices = _clean_choices(_STR_RE.findall(cm.group(1)))
            return ParsedTurn(narrative=narrative, choices=choices, valid_json=False)
        # 3) fallback: the whole thing is prose
        return ParsedTurn(narrative=full_text.strip(), choices=[], valid_json=False)
