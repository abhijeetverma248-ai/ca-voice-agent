import base64
import io
import os
import shutil
import sys
import urllib.request
import wave
from typing import TypedDict

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langgraph.graph import END, StateGraph
from pydantic import BaseModel

try:
    from langchain_ollama import ChatOllama
except Exception:
    ChatOllama = None

try:
    from piper import PiperVoice
except Exception:
    PiperVoice = None

try:
    from faster_whisper import WhisperModel
except Exception:
    WhisperModel = None

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IS_VERCEL = bool(os.environ.get("VERCEL"))

# --- 1. Devanagari Hindi Templates (Guardrail - LLM cannot invent tax law) ---
TEMPLATES = {
    "GST_NOTICE": {
        "plain_hindi": "जीएसटी में आपके जीएसटीआर-1 और जीएसटीआर-3बी में अंतर आया है। इसका मतलब है कि आपकी बिक्री के आंकड़े मेल नहीं खा रहे हैं।",
        "docs_needed": ["नोटिस की पीडीएफ", "उस महीने का जीएसटीआर-1", "उस महीने का जीएसटीआर-3बी"],
        "next_step": "कृपया नोटिस की तारीख नोट करें और सीए सर को भेज दें।",
    },
    "ITR_DEFECTIVE": {
        "plain_hindi": "आपके आईटीआर में कुछ जानकारी अधूरी या गलत है, इसलिए इसे डिफेक्टिव बताया गया है। इसे सुधारकर दोबारा फाइल करना होगा।",
        "docs_needed": ["आईटीआर एक्नॉलेजमेंट", "फॉर्म 16", "बैंक स्टेटमेंट"],
        "next_step": "कृपया सीए सर को आईटीआर एक्नॉलेजमेंट भेज दें।",
    },
    "FILING_STATUS": {
        "plain_hindi": "मैं आपकी फाइलिंग का स्टेटस चेक करके बताता हूँ। अगर कोई दस्तावेज़ बाकी है, तो मैं उसकी सूची भेज दूँगा।",
        "docs_needed": ["पैन नंबर के आखिरी 4 अंक"],
        "next_step": "कृपया बाकी दस्तावेज़ व्हाट्सऐप पर भेज दें।",
    },
    "HUMAN_REQUEST": {
        "plain_hindi": "बिल्कुल, मैं आपका संदेश सीए सर को भेज रहा हूँ। वे आपको दो घंटे में कॉल करेंगे।",
        "docs_needed": [],
        "next_step": "",
    },
    "UNCLEAR": {
        "plain_hindi": "माफ़ कीजिए, मैं आपकी बात ठीक से समझ नहीं पाया। कृपया दोबारा बताइए — क्या आपको जीएसटी नोटिस, आईटीआर डिफेक्टिव, फाइलिंग स्टेटस, या सीए सर से बात करने में मदद चाहिए?",
        "docs_needed": [],
        "next_step": "",
    },
}

# --- 2. Brain: LangGraph + Optional Ollama (Instant Keyword Router on Vercel) ---
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "" if IS_VERCEL else "http://localhost:11434").strip()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b").strip()
llm = (
    ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    if (ChatOllama is not None and OLLAMA_BASE_URL)
    else None
)


class CallState(TypedDict):
    user_message: str
    intent: str
    response: str
    docs_needed: list


def _keyword_intent(text: str) -> str:
    msg = text.lower()
    gst_kw = [
        "gst", "gstr", "notice", "mismatch", "3b", "sales",
        "जीएसटी", "जी एस टी", "जीएसटीआर", "नोटिस", "मिसमैच", "अंतर", "बिक्री", "थ्री बी", "3बी",
    ]
    itr_kw = [
        "itr", "defective", "income tax", "income", "return", "form 16", "form16", "tax return",
        "आईटीआर", "आई टी आर", "डिफेक्टिव", "इनकम टैक्स", "रिटर्न", "फॉर्म 16", "फॉर्म सोलह", "गलत", "अधूरी",
    ]
    human_kw = [
        "ca sir", "ca se", "human", "baat", "call", "agent", "phone", "talk to", "speak to", "callback",
        "सीए", "सी ए", "सर से", "बात", "कॉल", "फोन", "अकाउंटेंट",
    ]
    filing_kw = [
        "filing", "status", "pending", "pan", "document", "docs", "hui kya", "hua kya", "check", "filed",
        "फाइलिंग", "स्टेटस", "पेंडिंग", "हुई क्या", "हुआ क्या", "दस्तावेज", "दस्तावेज़", "पैन", "चेक",
    ]
    if any(k in msg for k in gst_kw):
        return "GST_NOTICE"
    if any(k in msg for k in itr_kw):
        return "ITR_DEFECTIVE"
    if any(k in msg for k in human_kw):
        return "HUMAN_REQUEST"
    if any(k in msg for k in filing_kw):
        return "FILING_STATUS"
    return "UNCLEAR"


def classify_intent(state: CallState):
    if llm is None:
        return {"intent": _keyword_intent(state["user_message"])}

    prompt = f"""Classify this Indian CA-firm client message into ONLY ONE label: GST_NOTICE, ITR_DEFECTIVE, FILING_STATUS, HUMAN_REQUEST, UNCLEAR
The message may be in Hindi (Devanagari), Hinglish, or English, and may contain minor speech-to-text errors.
Message: {state['user_message']}
Rules:
- GST / जीएसटी / GSTR / notice / नोटिस / mismatch / मिसमैच / बिक्री अंतर -> GST_NOTICE
- ITR / आईटीआर / defective / डिफेक्टिव / income tax / इनकम टैक्स / रिटर्न -> ITR_DEFECTIVE
- filing / फाइलिंग / status / स्टेटस / pending / पेंडिंग / hui kya / हुई क्या -> FILING_STATUS
- CA / सीए / sir / सर / baat / बात / human / call / कॉल / फोन -> HUMAN_REQUEST
- Unrelated, gibberish, or does not clearly match any of the above -> UNCLEAR
Reply with ONLY the single label. No explanation."""
    try:
        result = llm.invoke(prompt).content.strip().upper()
        for label in ["GST_NOTICE", "ITR_DEFECTIVE", "FILING_STATUS", "HUMAN_REQUEST", "UNCLEAR"]:
            if label in result:
                return {"intent": label}
        return {"intent": _keyword_intent(state["user_message"])}
    except Exception as e:
        print(f"[WARN] Ollama failed, using keyword fallback: {e}", flush=True)
        return {"intent": _keyword_intent(state["user_message"])}


def explain_with_template(state: CallState):
    template = TEMPLATES.get(state["intent"], TEMPLATES["UNCLEAR"])
    if not template["docs_needed"]:
        response = template["plain_hindi"]
    else:
        docs = ", ".join(template["docs_needed"])
        response = f"{template['plain_hindi']} आपको ये दस्तावेज़ चाहिए: {docs}। {template['next_step']}"
    return {"response": response, "docs_needed": template["docs_needed"]}


def create_ticket(state: CallState):
    print("\n--- TICKET CREATED ---", flush=True)
    print(f"Intent: {state['intent']}", flush=True)
    print(f"User: {state['user_message']}", flush=True)
    print(f"Response: {state['response']}", flush=True)
    print(f"Docs Needed: {state['docs_needed']}", flush=True)
    print("----------------------\n", flush=True)
    return {}


graph = StateGraph(CallState)
graph.add_node("classify", classify_intent)
graph.add_node("explain", explain_with_template)
graph.add_node("ticket", create_ticket)
graph.add_edge("classify", "explain")
graph.add_edge("explain", "ticket")
graph.add_edge("ticket", END)
graph.set_entry_point("classify")
agent_app = graph.compile()

# --- 3. Ears: Faster-Whisper (Local Hindi/Hinglish STT; disabled on Vercel serverless) ---
WHISPER_PROMPT = (
    "नमस्ते, मुझे जीएसटी नोटिस आया है, जीएसटीआर-1 और जीएसटीआर-3बी में मिसमैच है। "
    "मेरा आईटीआर डिफेक्टिव हो गया है, इनकम टैक्स रिटर्न फाइलिंग हुई क्या, स्टेटस बताइए। "
    "पैन नंबर, फॉर्म 16, बैंक स्टेटमेंट। मुझे सीए सर से बात करनी है, कॉल कीजिए।"
)
whisper_model = None
if not IS_VERCEL and WhisperModel is not None:
    try:
        print("Loading Whisper (small) for Hindi/Hinglish STT...", flush=True)
        whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
        print("[OK] Whisper loaded (small, cpu, int8)", flush=True)
    except Exception as e:
        print(f"[WARN] Failed to load Whisper: {e}", flush=True)


def _decode_wav_to_16k_float32(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1, dtype=np.float32)

    if audio.size == 0:
        return audio

    audio = audio - float(np.mean(audio))

    target_sr = 16000
    if framerate != target_sr and audio.size > 0:
        n_out = int(round(len(audio) * target_sr / framerate))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    return audio


def transcribe_wav_bytes(wav_bytes: bytes, language: str = "hi") -> str:
    if whisper_model is None:
        raise RuntimeError("Whisper model is not loaded on this server.")

    audio = _decode_wav_to_16k_float32(wav_bytes)
    if audio.size < 1600:
        return ""

    peak = float(np.abs(audio).max())
    rms = float(np.sqrt(np.mean(audio ** 2)))
    print(f"[Voice] samples={audio.size} ({audio.size/16000:.1f}s) peak={peak:.4f} rms={rms:.5f} lang={language}", flush=True)

    if peak < 0.0005:
        return ""

    ref = float(np.percentile(np.abs(audio), 99.5))
    ref = ref if ref > 1e-5 else peak
    if ref < 0.6:
        gain = min(0.7 / ref, 80.0)
        audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)

    if not IS_VERCEL:
        try:
            pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(os.path.join(BASE_DIR, "input.wav"), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm16.tobytes())
        except Exception:
            pass

    lang_code = "en" if language.lower().startswith("en") else "hi"
    prompt = WHISPER_PROMPT if lang_code == "hi" else (
        "GST notice, GSTR-1, GSTR-3B mismatch, ITR defective, income tax return filing status, CA sir."
    )

    segments, _ = whisper_model.transcribe(
        audio,
        language=lang_code,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 500, "speech_pad_ms": 400},
        initial_prompt=prompt,
        condition_on_previous_text=False,
    )
    text = " ".join(s.text for s in segments).strip()

    if not text and peak >= 0.002:
        segments, _ = whisper_model.transcribe(
            audio,
            language=lang_code,
            beam_size=5,
            vad_filter=False,
            initial_prompt=prompt,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text for s in segments).strip()

    print(f"[Whisper] Transcribed: {text}", flush=True)
    return text


# --- 4. Mouth: Piper Hindi Voice (Local file or lazy-cached in /tmp on Vercel) ---
PIPER_MODEL_NAME = "hi_IN-pratham-medium.onnx"
PIPER_HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/pratham/medium"
LOCAL_VOICE_PATH = os.path.join(BASE_DIR, "voices", PIPER_MODEL_NAME)
LOCAL_CONFIG_PATH = LOCAL_VOICE_PATH + ".json"

piper_voice = None
_piper_load_attempted = False


def get_piper_voice():
    global piper_voice, _piper_load_attempted
    if piper_voice is not None or _piper_load_attempted:
        return piper_voice
    _piper_load_attempted = True

    if PiperVoice is None:
        print("[WARN] piper-tts is not installed", flush=True)
        return None

    try:
        if os.path.exists(LOCAL_VOICE_PATH):
            piper_voice = PiperVoice.load(LOCAL_VOICE_PATH)
            print(f"[OK] Piper loaded: {LOCAL_VOICE_PATH}", flush=True)
            return piper_voice

        # Serverless cold-start fallback: cache model in /tmp/voices
        tmp_dir = "/tmp/voices"
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_model = os.path.join(tmp_dir, PIPER_MODEL_NAME)
        tmp_cfg = tmp_model + ".json"

        if not os.path.exists(tmp_cfg):
            if os.path.exists(LOCAL_CONFIG_PATH):
                shutil.copyfile(LOCAL_CONFIG_PATH, tmp_cfg)
            else:
                urllib.request.urlretrieve(f"{PIPER_HF_BASE}/{PIPER_MODEL_NAME}.json", tmp_cfg)

        if not os.path.exists(tmp_model):
            print("[INFO] Downloading Piper Hindi voice model to /tmp/voices ...", flush=True)
            urllib.request.urlretrieve(f"{PIPER_HF_BASE}/{PIPER_MODEL_NAME}", tmp_model)

        piper_voice = PiperVoice.load(tmp_model)
        print(f"[OK] Piper loaded from cache: {tmp_model}", flush=True)
        return piper_voice
    except Exception as e:
        print(f"[WARN] Piper voice unavailable: {e}", flush=True)
        return None


# Eagerly load Piper when running locally
if not IS_VERCEL:
    get_piper_voice()


def synthesize_wav_base64(text: str) -> str | None:
    voice = get_piper_voice()
    if voice is None:
        return None
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# --- 5. FastAPI App ---
app = FastAPI(title="CA Voice Agent API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


@app.get("/")
@app.get("/index.html")
def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"), media_type="text/html; charset=utf-8")


@app.get("/pitch")
@app.get("/pitch_deck.html")
def serve_pitch_deck():
    pitch_path = os.path.join(BASE_DIR, "pitch_deck.html")
    if not os.path.exists(pitch_path):
        raise HTTPException(status_code=404, detail="Pitch deck not found")
    return FileResponse(pitch_path, media_type="text/html; charset=utf-8")


@app.get("/download/ca-voice-agent-skill.zip")
@app.get("/skill.zip")
def download_skill_zip():
    zip_path = os.path.join(BASE_DIR, "ca-voice-agent-skill.zip")
    if not os.path.exists(zip_path):
        raise HTTPException(status_code=404, detail="Skill zip not found")
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename="ca-voice-agent-skill.zip",
    )


@app.get("/api/health")
def health():
    return {
        "whisper_ready": whisper_model is not None,
        "piper_ready": piper_voice is not None or PiperVoice is not None,
        "ollama_configured": llm is not None,
        "runtime": "vercel" if IS_VERCEL else "local",
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    user_text = req.message.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    result = agent_app.invoke({"user_message": user_text})
    reply_text = result["response"]
    audio_b64 = synthesize_wav_base64(reply_text)

    return {
        "user_message": user_text,
        "intent": result["intent"],
        "response": reply_text,
        "docs_needed": result.get("docs_needed", []),
        "audio_base64": audio_b64,
    }


@app.post("/api/voice")
async def voice_chat(request: Request, language: str = "hi"):
    if whisper_model is None:
        raise HTTPException(
            status_code=503,
            detail="Server-side Whisper STT is only active in local mode; use browser speech or /api/chat.",
        )

    wav_bytes = await request.body()
    if not wav_bytes:
        raise HTTPException(status_code=400, detail="Empty audio payload")

    try:
        user_text = transcribe_wav_bytes(wav_bytes, language=language)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio transcription failed: {e}")

    if not user_text:
        return {
            "user_message": "",
            "intent": "NO_SPEECH",
            "response": "कोई स्पष्ट आवाज़ सुनाई नहीं दी। कृपया माइक के पास आकर थोड़ा ज़ोर से और साफ़ बोलें।",
            "docs_needed": [],
            "audio_base64": None,
        }

    result = agent_app.invoke({"user_message": user_text})
    reply_text = result["response"]
    audio_b64 = synthesize_wav_base64(reply_text)

    return {
        "user_message": user_text,
        "intent": result["intent"],
        "response": reply_text,
        "docs_needed": result.get("docs_needed", []),
        "audio_base64": audio_b64,
    }


if __name__ == "__main__":
    import uvicorn

    print("Starting CA Voice Agent server at http://localhost:8005 ...", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8005)
