"""Home Assistant integration (REST + WebSocket) and natural-language entity resolution."""

from .client import (
    EntityInfo,
    HomeAssistantAuthError,
    HomeAssistantClient,
    HomeAssistantError,
    HomeAssistantUnavailable,
)
from .resolver import Resolution, resolve_target

__all__ = [
    "EntityInfo",
    "HomeAssistantAuthError",
    "HomeAssistantClient",
    "HomeAssistantError",
    "HomeAssistantUnavailable",
    "Resolution",
    "resolve_target",
]
