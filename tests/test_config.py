import pytest

from scp_assistant.config import ConfigError, interpolate_env, load_settings


def test_shipped_config_loads(monkeypatch):
    monkeypatch.setenv("HA_TOKEN", "secret")
    monkeypatch.setenv("AUDIO_INPUT_DEVICE", "2")
    s = load_settings(env_file="does-not-exist.env")
    assert s.homeassistant.token == "secret"
    assert s.llm.num_ctx >= 8192
    assert s.audio.input_device == 2  # numeric string -> device index
    assert s.audio.output_device is None  # empty placeholder -> system default


def test_interpolation_defaults(monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    monkeypatch.setenv("YES", "value")
    assert interpolate_env("${NOPE:-qwen2.5:14b}") == "qwen2.5:14b"
    assert interpolate_env("x-${YES}-y") == "x-value-y"
    assert interpolate_env({"a": ["${NOPE:-}"]}) == {"a": [None]}


def test_typo_in_config_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("llm:\n  temprature: 0.2\n")
    with pytest.raises(ConfigError, match="temprature"):
        load_settings(bad, env_file="does-not-exist.env")
