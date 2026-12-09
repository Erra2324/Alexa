from scp_assistant.personality import PersonaFilter, render_template
from scp_assistant.text_processing import SentenceChunker, normalize_for_speech


def chunk_all(parts: list[str]) -> list[str]:
    c = SentenceChunker()
    out: list[str] = []
    for p in parts:
        out += c.feed(p)
    return out + c.flush()


def test_chunker_splits_streamed_sentences():
    parts = ["Status ack", "nowledged. Illumination in the kitchen ", "zone has been activated. All", " changes logged."]
    assert chunk_all(parts) == [
        "Status acknowledged.",
        "Illumination in the kitchen zone has been activated.",
        "All changes logged.",
    ]


def test_chunker_keeps_decimals_and_abbreviations():
    text = "Reading: 21.5 degrees, e.g. nominal. Dr. Bright approves. Next."
    assert chunk_all([text]) == ["Reading: 21.5 degrees, e.g. nominal.", "Dr. Bright approves.", "Next."]


def test_chunker_splits_on_newlines():
    assert chunk_all(["First line without stop\nSecond line here."]) == [
        "First line without stop",
        "Second line here.",
    ]


def test_persona_filter_strips_casual_style(personality):
    f = PersonaFilter(personality.substitutions)
    assert f.apply("Sure! The lights are on 😀!") == "The lights are on."
    assert f.apply("Sure!") == "Acknowledged."
    assert f.apply("Sure! Status acknowledged.") == "Status acknowledged."
    assert f.apply("**Notice:** door open :)") == "Notice: door open"
    assert f.apply("Hey there, happy to help!") == ""
    assert f.apply("Okay, the kitchen is now dark.") == "The kitchen is now dark."
    assert f.apply("- Item one") == "Item one"
    assert f.apply("Really?!") == "Really?"


def test_persona_filter_leaves_formal_text_alone(personality):
    f = PersonaFilter(personality.substitutions)
    text = "Status acknowledged. Environmental control set to 21.5 degrees Celsius."
    assert f.apply(text) == text


def test_template_keeps_unknown_and_literal_braces():
    assert render_template("{{a}} {json: 1} {{ missing }}", {"a": "X"}) == "X {json: 1} {{ missing }}"


def test_system_prompt_is_locked_and_rendered(personality):
    prompt = personality.build_system_prompt("Registered zones: Kitchen.")
    assert "AARC-7" in prompt and "Site-R1" in prompt
    assert "Request denied" in prompt
    assert "Registered zones: Kitchen." in prompt
    assert "{{" not in prompt  # every placeholder resolved


def test_german_profile_inherits_directive():
    from pathlib import Path

    from scp_assistant.personality import load_personality

    root = Path(__file__).resolve().parent.parent / "config" / "personality"
    de = load_personality(root, "scp_archival_de")
    en = load_personality(root, "scp_archival")
    assert de.system_prompt == en.system_prompt
    assert "Eingabe" in de.canned["wake_ack"]
    assert PersonaFilter(de.substitutions).apply("Klar, das Licht ist an.") == "Das Licht ist an."
    assert PersonaFilter(de.substitutions).apply("Gerne!") == "Bestätigt."


def test_normalize_for_speech():
    out = normalize_for_speech("AARC-7 reports 21.5°C, 40% humidity for light.kitchen_ceiling.")
    assert out == "A A R C 7 reports 21.5 degrees Celsius, 40 percent humidity for kitchen ceiling."
    assert normalize_for_speech("21°C", "de") == "21 Grad Celsius"
