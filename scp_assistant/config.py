"""Configuration: YAML file + .env, validated with pydantic.

Design notes
------------
* ``config/config.yaml`` holds all non-secret settings. Values may reference
  environment variables with ``${VAR}`` or ``${VAR:-default}``; the ``.env``
  file is loaded first, so secrets (the Home Assistant token) never have to be
  written into the YAML.
* Every section uses ``extra="forbid"``: a typo such as ``temprature`` fails
  loudly at start-up instead of being silently ignored.
* Relative paths are resolved against the project root, so the assistant can
  be started from any working directory (important for launchd/systemd).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(RuntimeError):
    """Raised when the configuration cannot be loaded or is invalid."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
class AssistantConfig(_Section):
    designation: str = "AARC-7"
    site_name: str = "Site-R1, Residential Annex"
    operator_title: str = "Researcher"
    language: str = "English"
    mode: Literal["text", "push_to_talk", "wakeword", "continuous"] = "text"
    # Conversation context is purged after this many idle minutes. Voice
    # assistants otherwise drag stale context into unrelated new requests.
    idle_reset_minutes: float = 10.0
    data_dir: str = "data"


class PersonalityConfig(_Section):
    profile: str = "scp_archival"
    directory: str = "config/personality"
    # Appends a short protocol reminder (and the current time) to the latest
    # user message. Keeps small models in register during long sessions.
    reinforcement: bool = True
    # Deterministic post-filter (emojis, exclamation marks, casual openers).
    sanitize_output: bool = True


class LLMEndpointConfig(_Section):
    backend: Literal["ollama", "openai_compat"] = "ollama"
    model: str = "qwen2.5:14b"
    # Ollama: http://localhost:11434 ; OpenAI-compatible: http://localhost:8080/v1
    host: str = "http://localhost:11434"
    api_key: Optional[str] = None


class LLMFallbackConfig(LLMEndpointConfig):
    enabled: bool = False


class LLMConfig(LLMEndpointConfig):
    temperature: float = 0.3
    top_p: float = 0.9
    # Ollama silently truncates prompts longer than num_ctx. System prompt +
    # tool schemas alone are ~3k tokens, so the small default is not enough.
    num_ctx: int = 8192
    keep_alive: Union[int, str] = "30m"  # duration string or seconds; -1 = keep loaded forever
    max_response_tokens: int = 512
    request_timeout: float = 120.0
    connect_timeout: float = 5.0
    max_tool_rounds: int = 5
    # Only for "thinking" models (e.g. qwen3). None = do not send the flag.
    think: Optional[bool] = None
    warmup: bool = True
    fallback: LLMFallbackConfig = Field(default_factory=LLMFallbackConfig)


class MemoryConfig(_Section):
    max_turns: int = 10
    max_chars: int = 16000
    # Tool results from earlier turns are shortened to this many characters.
    tool_result_history_chars: int = 600


class HomeAssistantConfig(_Section):
    enabled: bool = True
    url: str = "http://homeassistant.local:8123"
    token: str = ""
    verify_ssl: bool = True
    timeout: float = 8.0
    websocket: bool = True
    # Circuit breaker: after a connection failure, fail fast for this long
    # instead of letting every tool call wait for a network timeout.
    retry_after_seconds: float = 15.0
    allowed_domains: list[str] = Field(
        default_factory=lambda: [
            "light", "switch", "input_boolean", "fan", "climate", "cover",
            "media_player", "scene", "script", "sensor", "binary_sensor",
            "weather", "calendar", "lock", "vacuum", "humidifier",
        ]
    )
    include_entities: list[str] = Field(default_factory=list)  # glob patterns
    exclude_entities: list[str] = Field(default_factory=list)  # glob patterns
    respect_assist_exposure: bool = False
    inject_entities_max: int = 80
    allow_unlock: bool = False
    enable_generic_service_tool: bool = False


class AnnouncementRule(_Section):
    entity_id: str  # glob allowed, e.g. binary_sensor.*_door
    to: Optional[str] = None
    from_state: Optional[str] = Field(default=None, alias="from")
    message: str
    cooldown_seconds: float = 60.0


class AnnouncementsConfig(_Section):
    enabled: bool = False
    rules: list[AnnouncementRule] = Field(default_factory=list)


class ToolsConfig(_Section):
    modules: list[str] = Field(
        default_factory=lambda: [
            "scp_assistant.tools.homeassistant_tools",
            "scp_assistant.tools.system_tools",
            "scp_assistant.tools.reports",
        ]
    )
    disabled: list[str] = Field(default_factory=list)
    timeout_seconds: float = 15.0


class STTConfig(_Section):
    model: str = "small.en"
    device: str = "cpu"  # CTranslate2 has no Metal backend; int8 on CPU is fast on M-series
    compute_type: str = "int8"
    language: Optional[str] = "en"
    beam_size: int = 1
    cpu_threads: int = 0  # 0 = library default
    download_root: Optional[str] = None
    no_speech_threshold: float = 0.6
    extra_hint_words: list[str] = Field(default_factory=list)
    hallucination_blocklist: list[str] = Field(
        default_factory=lambda: [
            "thank you", "thank you.", "thanks for watching", "thanks for watching!",
            "you", "bye", "bye.", ".", "subtitles by the amara.org community",
        ]
    )


class TTSConfig(_Section):
    enabled: bool = True
    voice_path: str = "models/piper/en_GB-alan-medium.onnx"
    length_scale: float = 1.0  # > 1 slower, < 1 faster
    noise_scale: Optional[float] = None
    noise_w_scale: Optional[float] = None
    speaker_id: Optional[int] = None
    volume: float = 1.0
    effect: Literal["none", "intercom", "terminal"] = "none"
    post_speech_silence: float = 0.25  # mic stays muted this long after playback


class WakeWordConfig(_Section):
    models: list[str] = Field(default_factory=lambda: ["hey_jarvis"])
    threshold: float = 0.5
    ack: Literal["chime", "speech", "none"] = "chime"
    follow_up_seconds: float = 5.0


class AudioConfig(_Section):
    # Device index (int) or a substring of the device name (str).
    input_device: Optional[Union[int, str]] = None
    output_device: Optional[Union[int, str]] = None

    @field_validator("input_device", "output_device", mode="before")
    @classmethod
    def _numeric_index(cls, value: Any) -> Any:
        # Values from .env arrive as strings; "2" must mean device index 2,
        # not "first device whose name contains 2".
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value.strip())
        return value


class VADConfig(_Section):
    engine: Literal["webrtc", "energy"] = "webrtc"
    aggressiveness: int = Field(default=2, ge=0, le=3)
    energy_margin_db: float = 12.0
    silence_ms: int = 800
    min_speech_ms: int = 250
    max_utterance_s: float = 15.0
    start_timeout_s: float = 6.0
    preroll_ms: int = 320


class LoggingConfig(_Section):
    level: str = "INFO"
    directory: str = "logs"
    app_log_file: str = "assistant.log"
    interactions_file: str = "interactions.jsonl"
    max_bytes: int = 5_000_000
    backup_count: int = 5


class Settings(_Section):
    assistant: AssistantConfig = Field(default_factory=AssistantConfig)
    personality: PersonalityConfig = Field(default_factory=PersonalityConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    homeassistant: HomeAssistantConfig = Field(default_factory=HomeAssistantConfig)
    announcements: AnnouncementsConfig = Field(default_factory=AnnouncementsConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    wakeword: WakeWordConfig = Field(default_factory=WakeWordConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #
def resolve_path(path: str | Path) -> Path:
    """Resolve ``path`` relative to the project root (absolute paths unchanged)."""
    p = Path(os.path.expanduser(str(path)))
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def interpolate_env(value: Any) -> Any:
    """Recursively replace ``${VAR}`` / ``${VAR:-default}`` with environment values.

    A string that consists of a single placeholder which resolves to an empty
    string becomes ``None`` so optional settings (e.g. audio devices) can be
    left blank in ``.env``.
    """
    if isinstance(value, str):
        def _sub(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            return os.environ.get(name, default if default is not None else "")

        result = _ENV_PATTERN.sub(_sub, value)
        if result == "" and _ENV_PATTERN.fullmatch(value.strip()):
            return None
        return result
    if isinstance(value, dict):
        return {k: interpolate_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate_env(v) for v in value]
    return value


# Keys whose None value is meaningful (must not be dropped).
_NULLABLE_KEYS = {"input_device", "output_device", "think", "language", "speaker_id",
                  "noise_scale", "noise_w_scale", "download_root", "api_key"}


def _drop_none_except_nullable(value: Any) -> Any:
    """Remove ``None`` entries so pydantic falls back to field defaults.

    An empty ``${VAR:-}`` placeholder therefore means "use the default",
    except for the keys above where ``None`` is a real value (e.g. "use the
    system default audio device").
    """
    if isinstance(value, dict):
        return {
            k: _drop_none_except_nullable(v)
            for k, v in value.items()
            if v is not None or k in _NULLABLE_KEYS
        }
    if isinstance(value, list):
        return [_drop_none_except_nullable(v) for v in value]
    return value


def load_settings(
    config_path: str | Path | None = None,
    env_file: str | Path | None = None,
) -> Settings:
    """Load ``.env`` + YAML config and return validated :class:`Settings`."""
    env_path = resolve_path(env_file) if env_file else PROJECT_ROOT / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv
        except ImportError as exc:  # pragma: no cover - dependency missing
            raise ConfigError("python-dotenv is not installed (pip install -r requirements.txt)") from exc
        # override=False: real environment variables win over the .env file.
        load_dotenv(env_path, override=False)

    path = resolve_path(config_path) if config_path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if path.exists():
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"{path} must contain a mapping at the top level")
    elif config_path:
        raise ConfigError(f"Configuration file not found: {path}")

    data = _drop_none_except_nullable(interpolate_env(raw))
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {path}:\n{exc}") from exc
