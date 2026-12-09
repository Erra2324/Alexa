"""Voice pipeline: microphone, VAD, wake word, STT (faster-whisper), TTS (Piper).

Heavy dependencies are imported lazily inside each class so the text mode
runs without any audio packages installed.
"""
