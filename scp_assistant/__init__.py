"""SCP Foundation-style local AI assistant.

A local-first voice assistant: Ollama (or any OpenAI-compatible local server)
for reasoning, Home Assistant for device control, faster-whisper for speech
recognition, Piper for speech synthesis and openWakeWord for activation.

Package layout (separation of concerns):

    config.py          settings model + YAML/.env loading
    personality.py     locked system prompt, canned lines, output filter
    text_processing.py sentence chunking + speech normalisation
    llm/               model backends (Ollama, OpenAI-compatible/MLX, failover)
    agent/             tool-calling loop + conversation memory
    tools/             tool registry and tool modules (HA, system, reports)
    homeassistant/     REST + WebSocket client, entity resolver
    voice/             microphone, VAD, STT, TTS, wake word, speaker
    interfaces/        text REPL and voice loop
    app.py             wires everything together
"""

__version__ = "1.0.0"
