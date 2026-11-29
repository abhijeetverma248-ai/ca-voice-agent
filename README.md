# CA Voice Agent - 100% Open Source

Voice AI that answers a CA/CS firm's phone 24x7, explains GST / ITR / ROC notices in plain Hinglish, and creates a ticket for the CA.

## Stack - ₹0 Cost
- Brain: LangGraph + Ollama (Qwen 2.5 7B)
- Ears: Faster-Whisper
- Mouth: Piper TTS (Hindi)
- No OpenAI, No Vapi, No Retell

## What it does
1. Client says: "Mujhe GST notice aaya hai"
2. Agent classifies: GST_NOTICE
3. Agent replies from template (never hallucinates tax law)
4. Creates ticket + docs needed list

## Run it
```bash
pip install -r requirements.txt
ollama pull qwen2.5:7b
python full_voice.py
