---
name: ca-voice-agent
description: >-
  Triage Indian CA/CS firm client queries in Hindi, Hinglish, and English for GST
  notices, defective ITRs, filing status, and CA callback requests using
  deterministic CA-approved templates with zero tax-law hallucination, or run and
  deploy the open-source CA Voice Agent stack (Faster-Whisper, LangGraph, Ollama,
  Piper Hindi TTS, FastAPI). Use when handling Indian CA firm client support,
  building guardrailed vernacular tax voice workflows, or deploying this agent.
---

# CA Voice Agent Skill

A guardrailed, zero-hallucination vernacular voice and chat assistant workflow for Indian Chartered Accountant (CA) and Company Secretary (CS) firms.

## Core Guardrail Rules

1. **Never invent tax law, sections, penalties, or deadlines.** Always answer client tax queries strictly from the vetted templates in [resources/templates.json](./resources/templates.json).
2. **Classify first, then render.** Map every incoming Hindi, Hinglish, or English message to exactly one intent: `GST_NOTICE`, `ITR_DEFECTIVE`, `FILING_STATUS`, `HUMAN_REQUEST`, or `UNCLEAR`.
3. **Never force a tax diagnosis on unclear input.** If the message is unrelated or garbled by speech-to-text, classify as `UNCLEAR` and ask the client to repeat politely in Hindi.
4. **Protect client privacy.** Do not request full PAN, Aadhaar, passwords, or OTPs — ask only for the last 4 digits of PAN when checking filing status, and route sensitive document uploads through the firm's official channel.

## Workflow 1: Triage a Client Query (Zero-Hallucination)

1. Read the intent rules and ticket schema in [references/compliance-flows.md](./references/compliance-flows.md).
2. Classify the user's message (Devanagari Hindi, Hinglish, or English) into one of the 5 intents.
3. Load the matching response and document checklist from [resources/templates.json](./resources/templates.json) — or run the included helper script for deterministic JSON output:
   ```bash
   python scripts/classify_and_reply.py "मुझे जीएसटी नोटिस आया है"
   ```
4. Return:
   - The **Devanagari Hindi** response (suitable for Piper Hindi TTS or WhatsApp/chat).
   - The **required documents checklist** (`docs_needed`).
   - A structured **CA Ticket** containing `intent`, `user_message`, `docs_needed`, and `next_step`.

## Workflow 2: Run or Deploy the ₹0 Voice Stack

Consult [references/architecture.md](./references/architecture.md) for full setup and deployment instructions covering:

- **Local offline mode (₹0 API cost):** Faster-Whisper (`small`, CPU `int8`) with CA Hindi prompt + LangGraph + Ollama (`qwen2.5:7b`) + Piper Hindi TTS (`hi_IN-pratham-medium`) + FastAPI (`server.py` / `index.html`).
- **Cloud web demo mode (Vercel Fluid Compute):** FastAPI entrypoint (`server:app` via `pyproject.toml`), instant Hindi/Hinglish intent router, lazy `/tmp` Piper Hindi TTS caching, and browser Hindi speech recognition fallback.

## Verification

Validate the bundled templates and classifier at any time:

```bash
python scripts/classify_and_reply.py --self-test
```

Confirm all 5 test cases (`GST_NOTICE`, `ITR_DEFECTIVE`, `FILING_STATUS`, `HUMAN_REQUEST`, `UNCLEAR`) pass with exit code `0`.
