# CA Voice Agent Architecture (₹0 Open-Source Stack)

## Pipeline Overview

```text
Client Hindi/Hinglish Speech
  -> 16 kHz Mono WAV Capture (Web Audio API + adaptive noise floor + silence VAD)
  -> Faster-Whisper small (CPU int8, CA-domain Hindi prompt, 99.5th-pct gain boost)
  -> LangGraph StateGraph (classify -> explain -> ticket)
       - Local: Ollama Qwen 2.5 7B with deterministic keyword fallback
       - Vercel: Instant Hindi/Hinglish keyword router (or optional OLLAMA_BASE_URL)
  -> Guardrail Templates (CA-approved Devanagari Hindi, 0% hallucination)
  -> Piper Hindi TTS (hi_IN-pratham-medium.onnx -> WAV base64)
  -> Browser playback + Structured CA Ticket
```

## Local Runbook (100% Offline, ₹0 Cost)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt faster-whisper sounddevice soundfile
   ```
2. Pull the local intent model in Ollama:
   ```bash
   ollama pull qwen2.5:7b
   ```
3. Place Piper Hindi voice files in `voices/`:
   - `voices/hi_IN-pratham-medium.onnx`
   - `voices/hi_IN-pratham-medium.onnx.json`
4. Start the web server or local voice CLI:
   ```bash
   python server.py        # Web UI at http://localhost:8005
   python full_voice.py    # Terminal voice loop
   ```

## Vercel Deployment (FastAPI on Fluid Compute)

- Entrypoint configured in `pyproject.toml` under `[tool.vercel] entrypoint = "server:app"`.
- `GET /api/health` reports `whisper_ready`, `piper_ready`, `ollama_configured`, and `runtime` (`"vercel"` vs `"local"`).
- On Vercel, `server.py` lazy-caches `hi_IN-pratham-medium.onnx` into `/tmp/voices/` on cold start and skips localhost Ollama calls; `index.html` automatically switches to browser Hindi SpeechRecognition plus one-click sample query chips.
