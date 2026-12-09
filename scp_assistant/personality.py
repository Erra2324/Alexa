"""Personality: locked system prompt, canned lines and a deterministic output filter.

How the persona is "locked"
---------------------------
1. The system prompt lives in a YAML profile on disk and is the *only* source
   of behavioural instructions. Nothing at runtime (user speech, tool output)
   can replace it: the agent always rebuilds the message list with this
   prompt in position 0 and there is no tool or command that edits it.
2. The prompt itself instructs the model to refuse persona changes.
3. A short reinforcement note is attached to the latest user message on every
   request (small models drift over long sessions otherwise).
4. :class:`PersonaFilter` post-processes every sentence and removes what a
   model may still slip in (emojis, exclamation marks, "Sure!", markdown).
5. A SHA-256 checksum of the rendered prompt is written to the interaction log
   at session start, so any change to the directive is auditable.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

_VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")

# Fallbacks so a trimmed-down custom profile never crashes the assistant.
_DEFAULT_CANNED = {
    "greeting": "{{designation}} online. Awaiting input.",
    "wake_ack": "Awaiting input.",
    "llm_unavailable": "Notice: the cognitive processing core is unavailable. The request cannot be processed.",
    "tool_limit": "Procedural limit reached. The request could not be completed.",
    "empty_response": "Input processed. No response was generated.",
    "not_understood": "Input not recognised. Repeat the request.",
    "cancelled": "Request withdrawn.",
    "reset": "Session context purged.",
    "shutdown": "{{designation}} entering standby.",
    "timer_done": "Notice: the timer designated {{label}} has elapsed.",
    "degraded_ha": "Warning: the facility control network is unreachable. Operating in degraded mode.",
    "degraded_llm": "Warning: the cognitive processing core is unavailable.",
}


def render_template(template: str, variables: dict[str, Any]) -> str:
    """Replace ``{{ name }}`` placeholders; unknown names are left untouched.

    A custom syntax is used instead of ``str.format`` so prompts may contain
    literal braces (JSON examples) without escaping.
    """

    def _sub(match: re.Match[str]) -> str:
        key = match.group(1)
        return str(variables[key]) if key in variables else match.group(0)

    return _VAR_RE.sub(_sub, template)


@dataclass
class Personality:
    name: str
    system_prompt: str
    examples: str = ""
    reinforcement: str = ""
    canned: dict[str, str] = field(default_factory=dict)
    substitutions: list[tuple[re.Pattern[str], str]] = field(default_factory=list)
    variables: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None

    def bind(self, **variables: Any) -> None:
        """Set the base template variables (designation, site name, ...)."""
        self.variables.update(variables)

    def render(self, template: str, **extra: Any) -> str:
        return render_template(template, {**self.variables, **extra})

    def build_system_prompt(self, facility_context: str = "") -> str:
        examples = self.render(self.examples)
        return self.render(
            self.system_prompt,
            examples=examples,
            facility_context=facility_context.strip() or "No facility inventory is available.",
        ).strip()

    def build_reinforcement(self, **extra: Any) -> str:
        return self.render(self.reinforcement, **extra).strip()

    def line(self, key: str, **extra: Any) -> str:
        """Return a canned in-persona line (used when the LLM cannot be asked)."""
        template = self.canned.get(key) or _DEFAULT_CANNED.get(key) or key
        return self.render(template, **extra).strip()

    @staticmethod
    def checksum(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _merge_profiles(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in child.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def _load_profile_dict(directory: Path, profile: str, _seen: set[str] | None = None) -> dict[str, Any]:
    seen = _seen or set()
    if profile in seen:
        raise ValueError(f"Circular 'extends' in personality profiles: {profile}")
    seen.add(profile)
    path = directory / f"{profile}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Personality profile not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Personality profile {path} must be a mapping")
    parent = data.get("extends")
    if parent:
        data = _merge_profiles(_load_profile_dict(directory, parent, seen), data)
    data["_path"] = str(path)
    return data


def load_personality(directory: Path, profile: str) -> Personality:
    data = _load_profile_dict(directory, profile)
    prompt = (data.get("system_prompt") or "").strip()
    if not prompt:
        raise ValueError(f"Personality profile '{profile}' has an empty system_prompt")

    substitutions: list[tuple[re.Pattern[str], str]] = []
    for item in data.get("substitutions") or []:
        try:
            substitutions.append((re.compile(item["pattern"], re.IGNORECASE), item.get("replace", "")))
        except (KeyError, re.error) as exc:
            log.warning("Ignoring invalid substitution %r in profile %s: %s", item, profile, exc)

    return Personality(
        name=data.get("name", profile),
        system_prompt=prompt,
        examples=(data.get("examples") or "").strip(),
        reinforcement=(data.get("reinforcement") or "").strip(),
        canned={k: str(v) for k, v in (data.get("canned") or {}).items()},
        substitutions=substitutions,
        source_path=Path(data["_path"]),
    )


# --------------------------------------------------------------------------- #
# Output filter
# --------------------------------------------------------------------------- #
_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # emoticons, pictographs, transport, symbols ext.
    "\U00002600-\U000027BF"  # misc symbols + dingbats
    "\U00002B00-\U00002BFF"  # stars, arrows (e.g. U+2B50)
    "\U0000FE0F\U0000200D"   # variation selector + zero-width joiner
    "]+"
)
_EMOTICON_RE = re.compile(r"(?<![\w])(?:[:;=][-^']?[)(DPp\]\[/\\|]+|<3|\^_\^|xD)(?![\w])")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")
_MD_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s*")
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|`+)")
_LOWER_AFTER_STOP_RE = re.compile(r"([.?]\s+)([a-z])")


class PersonaFilter:
    """Deterministic style enforcement applied to every emitted sentence."""

    def __init__(self, substitutions: list[tuple[re.Pattern[str], str]], enabled: bool = True) -> None:
        self.substitutions = substitutions
        self.enabled = enabled

    def apply(self, sentence: str) -> str:
        text = sentence.strip()
        if not self.enabled or not text:
            return text

        text = _EMOJI_RE.sub("", text)
        text = _EMOTICON_RE.sub("", text)
        text = _MD_LINK_RE.sub(r"\1", text)
        text = _MD_HEADING_RE.sub("", text)
        text = _MD_BULLET_RE.sub("", text)
        text = _MD_EMPHASIS_RE.sub("", text)

        # A cold system does not exclaim.
        text = re.sub(r"[?!]*\?[?!]*", "?", text)
        text = re.sub(r"!+", ".", text)
        text = text.replace("…", ".")
        text = re.sub(r"\.{2,}", ".", text)

        for pattern, replacement in self.substitutions:
            text = pattern.sub(replacement, text)

        text = re.sub(r"\s+([,.?;:])", r"\1", text)
        text = re.sub(r"\s{2,}", " ", text).strip(" ,;")
        if not re.search(r"\w", text):
            return ""
        text = text[0].upper() + text[1:]
        text = _LOWER_AFTER_STOP_RE.sub(lambda m: m.group(1) + m.group(2).upper(), text)
        return text
