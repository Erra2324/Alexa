"""Streaming text helpers: sentence chunking and speech normalisation.

Why chunk by sentence?
    Piper synthesises a whole utterance at once. Waiting for the full LLM
    answer before speaking would add several seconds of silence. Splitting the
    token stream into sentences lets the first sentence play while the model is
    still generating the rest (perceived latency drops to "time to first
    sentence"). The same chunker drives the text console so both interfaces
    apply identical filtering.
"""

from __future__ import annotations

import re

# Words that end with a period but do not end a sentence.
_ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "approx", "dr", "mr", "mrs", "ms", "st", "no",
    "nr", "ca", "min", "max", "fig", "dept", "est", "jr", "sr", "inc", "ltd",
    "z.b", "bzw", "usw", "ggf", "evtl", "u.a", "d.h", "bspw",
}

_BOUNDARY_RE = re.compile(r"[.!?](?:[\"')\]]*)(?=\s)|\n")


class SentenceChunker:
    """Accumulate streamed text and release complete sentences."""

    def __init__(self, min_chars: int = 10, max_chars: int = 280) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        if not text:
            return []
        self._buffer += text
        return self._drain(final=False)

    def flush(self) -> list[str]:
        out = self._drain(final=True)
        rest = self._buffer.strip()
        self._buffer = ""
        if rest:
            out.append(rest)
        return out

    def _drain(self, final: bool) -> list[str]:
        sentences: list[str] = []
        search_from = 0
        while True:
            match = _BOUNDARY_RE.search(self._buffer, search_from)
            if not match:
                break
            end = match.end()
            candidate = self._buffer[:end].strip()
            if match.group(0) != "\n" and self._is_abbreviation(self._buffer[: match.start() + 1]):
                search_from = end
                continue
            if len(candidate) < self.min_chars and match.group(0) != "\n":
                # Too short to be worth a separate TTS call; merge with the next.
                search_from = end
                continue
            if candidate:
                sentences.append(candidate)
            self._buffer = self._buffer[end:].lstrip()
            search_from = 0

        # Run-on text without punctuation: split at a comma/space to keep TTS fed.
        if not final and len(self._buffer) > self.max_chars:
            cut = max(self._buffer.rfind(", ", 0, self.max_chars), self._buffer.rfind(" ", 0, self.max_chars))
            if cut > self.min_chars:
                sentences.append(self._buffer[: cut + 1].strip())
                self._buffer = self._buffer[cut + 1 :].lstrip()
        return sentences

    @staticmethod
    def _is_abbreviation(text_up_to_period: str) -> bool:
        """True when the period closing ``text_up_to_period`` belongs to an abbreviation."""
        if not text_up_to_period.endswith("."):
            return False
        word = re.split(r"\s", text_up_to_period[:-1].rstrip())[-1].lower().lstrip("(\"'")
        if not word:
            return False
        if word in _ABBREVIATIONS:
            return True
        # Single letters ("J. Smith") and dotted initialisms ("U.S.").
        return bool(re.fullmatch(r"[a-z]|(?:[a-z]\.)+[a-z]", word))


# --------------------------------------------------------------------------- #
# Speech normalisation (applied right before TTS only)
# --------------------------------------------------------------------------- #
_ENTITY_ID_RE = re.compile(
    r"\b(?:light|switch|sensor|binary_sensor|climate|cover|fan|media_player|scene|script|"
    r"input_boolean|lock|weather|calendar|vacuum|humidifier)\.([a-z0-9_]+)\b"
)
_DESIGNATION_RE = re.compile(r"\b([A-Z]{2,5})-(\d+)\b")
_URL_RE = re.compile(r"https?://\S+")

_UNIT_REPLACEMENTS = [
    (re.compile(r"(\d)\s*°\s*C\b"), r"\1 degrees Celsius"),
    (re.compile(r"(\d)\s*°\s*F\b"), r"\1 degrees Fahrenheit"),
    (re.compile(r"(\d)\s*°"), r"\1 degrees"),
    (re.compile(r"(\d)\s*%"), r"\1 percent"),
    (re.compile(r"(\d)\s*kWh\b"), r"\1 kilowatt hours"),
    (re.compile(r"(\d)\s*W\b"), r"\1 watts"),
    (re.compile(r"(\d)\s*km/h\b"), r"\1 kilometres per hour"),
    (re.compile(r"(\d)\s*hPa\b"), r"\1 hectopascal"),
]

_GERMAN_UNIT_REPLACEMENTS = [
    (re.compile(r"(\d)\s*°\s*C\b"), r"\1 Grad Celsius"),
    (re.compile(r"(\d)\s*°"), r"\1 Grad"),
    (re.compile(r"(\d)\s*%"), r"\1 Prozent"),
    (re.compile(r"(\d)\s*km/h\b"), r"\1 Kilometer pro Stunde"),
]


def normalize_for_speech(text: str, language: str = "en") -> str:
    """Make text pleasant for a phonemiser: units, IDs, designations, symbols."""
    out = _URL_RE.sub("", text)
    out = _ENTITY_ID_RE.sub(lambda m: m.group(1).replace("_", " "), out)
    # "SCP-173" / "AARC-7" -> "S C P 173" so the designation is spelled out.
    out = _DESIGNATION_RE.sub(lambda m: " ".join(m.group(1)) + " " + m.group(2), out)
    out = re.sub(r"\bSCP\b", "S C P", out)
    rules = _GERMAN_UNIT_REPLACEMENTS if language.lower().startswith("de") else _UNIT_REPLACEMENTS
    for pattern, repl in rules:
        out = pattern.sub(repl, out)
    out = out.replace("_", " ").replace("&", " and " if not language.startswith("de") else " und ")
    out = re.sub(r"[*#`>|~]", " ", out)
    return re.sub(r"\s{2,}", " ", out).strip()
