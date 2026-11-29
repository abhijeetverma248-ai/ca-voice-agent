
# full_voice.py - CA Voice Agent - 100% Open Source, 0 Cost
# Run: python full_voice.py
# Needs: pip install piper-tts faster-whisper sounddevice soundfile langgraph langchain-ollama
# Needs: Ollama running + voices/hi_IN-pratham-medium.onnx + .json in same folder

import os
import json
import wave
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("=== CA Voice Agent - Starting ===")
print("Checking dependencies...")

# --- 1. TEMPLATES (Guardrail - LLM cannot invent tax law) ---
# Written in Devanagari Hindi so Piper's hi_IN-pratham-medium uses native Hindi phonemes
TEMPLATES = {
    "GST_NOTICE": {
        "plain_hindi": "जीएसटी में आपके जीएसटीआर-1 और जीएसटीआर-3बी में अंतर आया है। इसका मतलब है कि आपकी बिक्री के आंकड़े मेल नहीं खा रहे हैं।",
        "docs_needed": ["नोटिस की पीडीएफ", "उस महीने का जीएसटीआर-1", "उस महीने का जीएसटीआर-3बी"],
        "next_step": "कृपया नोटिस की तारीख नोट करें और सीए सर को भेज दें।"
    },
    "ITR_DEFECTIVE": {
        "plain_hindi": "आपके आईटीआर में कुछ जानकारी अधूरी या गलत है, इसलिए इसे डिफेक्टिव बताया गया है। इसे सुधारकर दोबारा फाइल करना होगा।",
        "docs_needed": ["आईटीआर एक्नॉलेजमेंट", "फॉर्म 16", "बैंक स्टेटमेंट"],
        "next_step": "कृपया सीए सर को आईटीआर एक्नॉलेजमेंट भेज दें।"
    },
    "FILING_STATUS": {
        "plain_hindi": "मैं आपकी फाइलिंग का स्टेटस चेक करके बताता हूँ। अगर कोई दस्तावेज़ बाकी है, तो मैं उसकी सूची भेज दूँगा।",
        "docs_needed": ["पैन नंबर के आखिरी 4 अंक"],
        "next_step": "कृपया बाकी दस्तावेज़ व्हाट्सऐप पर भेज दें।"
    },
    "HUMAN_REQUEST": {
        "plain_hindi": "बिल्कुल, मैं आपका संदेश सीए सर को भेज रहा हूँ। वे आपको दो घंटे में कॉल करेंगे।",
        "docs_needed": [],
        "next_step": ""
    }
}

# --- 2. BRAIN - LangGraph + Ollama ---
try:
    from typing import TypedDict
    from langgraph.graph import StateGraph, END
    from langchain_ollama import ChatOllama
    print("[OK] LangGraph + Ollama imported")
except Exception as e:
    print(f"[ERROR] LangGraph import failed: {e}")
    print("Run: pip install langgraph langchain-ollama")
    sys.exit(1)

llm = ChatOllama(model="qwen2.5:7b", base_url="http://localhost:11434", temperature=0)

class CallState(TypedDict):
    user_message: str
    intent: str
    response: str
    docs_needed: list

def _keyword_intent(text: str) -> str:
    msg = text.lower()
    gst_kw = ["gst", "gstr", "notice", "mismatch", "जीएसटी", "जी एस टी", "जीएसटीआर", "नोटिस", "मिसमैच", "अंतर"]
    itr_kw = ["itr", "defective", "income tax", "income", "आईटीआर", "आई टी आर", "डिफेक्टिव", "इनकम टैक्स", "रिटर्न"]
    human_kw = ["ca sir", "ca se", "human", "baat", "call", "agent", "सीए", "सी ए", "सर से", "बात", "कॉल"]
    if any(k in msg for k in gst_kw):
        return "GST_NOTICE"
    if any(k in msg for k in itr_kw):
        return "ITR_DEFECTIVE"
    if any(k in msg for k in human_kw):
        return "HUMAN_REQUEST"
    return "FILING_STATUS"

def classify_intent(state: CallState):
    prompt = f"""Classify this Indian CA-firm client message into ONLY ONE label: GST_NOTICE, ITR_DEFECTIVE, FILING_STATUS, HUMAN_REQUEST
The message may be in Hindi (Devanagari), Hinglish, or English, and may contain minor speech-to-text errors.
Message: {state['user_message']}
Rules:
- GST / जीएसटी / GSTR / notice / नोटिस / mismatch / मिसमैच -> GST_NOTICE
- ITR / आईटीआर / defective / डिफेक्टिव / income tax / इनकम टैक्स -> ITR_DEFECTIVE
- filing / फाइलिंग / status / स्टेटस / pending / पेंडिंग / hui kya -> FILING_STATUS
- CA / सीए / sir / सर / baat / बात / human / call / कॉल -> HUMAN_REQUEST
Reply with ONLY the single label. No explanation."""
    try:
        result = llm.invoke(prompt).content.strip().upper()
        for label in ["GST_NOTICE", "ITR_DEFECTIVE", "FILING_STATUS", "HUMAN_REQUEST"]:
            if label in result:
                return {"intent": label}
        return {"intent": _keyword_intent(state["user_message"])}
    except Exception as e:
        print(f"[WARN] Ollama failed, using keyword fallback: {e}")
        return {"intent": _keyword_intent(state["user_message"])}

def explain_with_template(state: CallState):
    template = TEMPLATES.get(state["intent"], TEMPLATES["FILING_STATUS"])
    if state["intent"] == "HUMAN_REQUEST":
        response = template["plain_hindi"]
    else:
        docs = ", ".join(template["docs_needed"])
        response = f"{template['plain_hindi']} आपको ये दस्तावेज़ चाहिए: {docs}। {template['next_step']}"
    return {"response": response, "docs_needed": template["docs_needed"]}

def create_ticket(state: CallState):
    print("\n--- TICKET CREATED ---")
    print(f"Intent: {state['intent']}")
    print(f"User: {state['user_message']}")
    print(f"Response: {state['response']}")
    print(f"Docs Needed: {state['docs_needed']}")
    print("----------------------\n")
    # Week 2: Save to Supabase here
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
print("[OK] LangGraph compiled")

# --- 3. EARS - Faster Whisper ---
print("Loading Whisper (this takes 20 sec first time)...")
SELECTED_MIC = None
WHISPER_PROMPT = (
    "नमस्ते, मुझे जीएसटी नोटिस आया है, जीएसटीआर-1 और जीएसटीआर-3बी में मिसमैच है। "
    "मेरा आईटीआर डिफेक्टिव हो गया है, इनकम टैक्स फाइलिंग हुई क्या, स्टेटस बताइए। "
    "मुझे सीए सर से बात करनी है।"
)
try:
    import numpy as np
    import sounddevice as sd
    import soundfile as sf
    from faster_whisper import WhisperModel
    whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
    default_in = sd.default.device[0]
    mic_name = sd.query_devices(default_in)["name"] if default_in is not None and default_in >= 0 else "Unknown"
    print(f"[OK] Whisper loaded | Default mic [{default_in}]: {mic_name}")
    HAS_AUDIO = True
except Exception as e:
    print(f"[WARN] Audio libs not found: {e}")
    print("Run: pip install faster-whisper sounddevice soundfile")
    print("Falling back to TEXT MODE - type instead of speaking")
    HAS_AUDIO = False

def _refresh_audio_devices():
    """Refresh PortAudio device list so hot-plugged/unplugged headphones update default mic."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass

def choose_mic():
    global SELECTED_MIC
    _refresh_audio_devices()
    print("\nAvailable microphones:")
    devices = sd.query_devices()
    input_ids = []
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            input_ids.append(idx)
            host = sd.query_hostapis(dev["hostapi"])["name"]
            marker = " *" if idx == (SELECTED_MIC if SELECTED_MIC is not None else sd.default.device[0]) else ""
            print(f"  [{idx}] {dev['name']} ({host}, {int(dev['default_samplerate'])} Hz){marker}")
    pick = input("Enter mic index (or 'auto' for system default, Enter to keep current): ").strip().lower()
    if pick == "auto":
        SELECTED_MIC = None
        print("[OK] Using Windows system default microphone")
    elif pick.isdigit() and int(pick) in input_ids:
        SELECTED_MIC = int(pick)
        print(f"[OK] Selected mic [{SELECTED_MIC}]: {devices[SELECTED_MIC]['name']}")
    elif pick:
        print("[WARN] Invalid mic index.")

def listen(duration=6):
    """Record audio (works for both headset and quiet hands-free laptop mic) and transcribe"""
    target_sr = 16000
    # Refresh devices when using default mic so unplugging/plugging headphones switches seamlessly
    if SELECTED_MIC is None:
        _refresh_audio_devices()

    dev_idx = SELECTED_MIC if SELECTED_MIC is not None else sd.default.device[0]
    dev_info = sd.query_devices(dev_idx)
    rec_sr = int(dev_info.get("default_samplerate") or target_sr)
    rec_ch = min(2, max(1, int(dev_info.get("max_input_channels") or 1)))

    # Brief pause so the Enter keystroke click doesn't get recorded by the laptop mic
    time.sleep(0.2)
    print(f"\n🎤 Boliye... ({duration} sec | mic: {dev_info['name']})", flush=True)
    try:
        audio = sd.rec(int(duration * rec_sr), samplerate=rec_sr, channels=rec_ch, dtype="float32", device=dev_idx)
        sd.wait()
    except Exception:
        rec_sr = target_sr
        rec_ch = 1
        audio = sd.rec(int(duration * rec_sr), samplerate=rec_sr, channels=1, dtype="float32", device=dev_idx)
        sd.wait()

    # Downmix stereo mic arrays (e.g. AMD Microphone Array) to mono
    if audio.ndim == 2 and audio.shape[1] > 1:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    else:
        audio = audio.reshape(-1).astype(np.float32)

    audio = audio - float(np.mean(audio))  # remove DC offset

    # Resample to 16 kHz for Whisper if recorded at native sample rate (e.g. 44.1k / 48k)
    if rec_sr != target_sr and audio.size > 0:
        n_out = int(round(len(audio) * target_sr / rec_sr))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    peak = float(np.abs(audio).max()) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    print(f"[Mic level] peak={peak:.4f}, rms={rms:.5f}", flush=True)

    # Only abort on true digital silence (hardware-muted / disconnected mic)
    if peak < 0.0005:
        print("[WARN] Mic se koi signal nahi aa raha (peak=0). Windows mic mute/permissions check karein ya 'mic' type karke doosra mic chunein.", flush=True)
        return ""

    # Robust normalization for quiet hands-free laptop mics:
    # use 99.5th percentile so transient clicks don't prevent speech from being boosted
    ref = float(np.percentile(np.abs(audio), 99.5))
    ref = ref if ref > 1e-5 else peak
    if ref < 0.6:
        gain = min(0.7 / ref, 80.0)
        audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)
        if peak < 0.02:
            print(f"[INFO] Quiet hands-free mic detected — boosted by {gain:.1f}x for Whisper.", flush=True)

    input_path = os.path.join(BASE_DIR, "input.wav")
    sf.write(input_path, audio, target_sr, subtype="PCM_16")
    print("Transcribing...", flush=True)

    # Pass 1D float32 array at 16kHz directly to bypass PyAV 19 / faster-whisper decode_audio incompatibility
    segments, _ = whisper_model.transcribe(
        audio,
        language="hi",
        beam_size=5,
        vad_filter=True,
        vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 500, "speech_pad_ms": 400},
        initial_prompt=WHISPER_PROMPT,
        condition_on_previous_text=False,
    )
    text = " ".join([s.text for s in segments]).strip()

    # Fallback once without VAD if VAD trimmed quiet hands-free speech
    if not text and peak >= 0.003:
        segments, _ = whisper_model.transcribe(
            audio,
            language="hi",
            beam_size=5,
            vad_filter=False,
            initial_prompt=WHISPER_PROMPT,
            condition_on_previous_text=False,
        )
        text = " ".join([s.text for s in segments]).strip()

    print(f"YOU SAID: {text}", flush=True)
    return text

# --- 4. MOUTH - Piper via pip (No .exe) ---
print("Loading Piper voice...")
try:
    from piper import PiperVoice
    VOICE_PATH = os.path.join(BASE_DIR, "voices", "hi_IN-pratham-medium.onnx")
    if not os.path.exists(VOICE_PATH):
        print(f"[ERROR] Voice not found at {VOICE_PATH}")
        print("Download from: https://huggingface.co/rhasspy/piper-voices/tree/main/hi/hi_IN/pratham/medium")
        print("Need BOTH .onnx and .onnx.json in voices/ folder")
        print("Continuing in TEXT-ONLY mode...")
        piper_voice = None
    else:
        piper_voice = PiperVoice.load(VOICE_PATH)
        print(f"[OK] Piper loaded: {VOICE_PATH}")
except Exception as e:
    print(f"[WARN] Piper failed: {e}")
    print("Run: pip install piper-tts")
    piper_voice = None

def speak(text):
    print(f"AGENT: {text}", flush=True)
    if piper_voice is None:
        print("[TEXT-ONLY] Piper not loaded, skipping audio")
        return
    try:
        reply_path = os.path.join(BASE_DIR, "reply.wav")
        with wave.open(reply_path, "wb") as wav_file:
            piper_voice.synthesize_wav(text, wav_file)
        print("🔊 Playing reply.wav...", flush=True)
        # Play audio - Windows
        if os.name == 'nt':
            import winsound
            winsound.PlaySound(reply_path, winsound.SND_FILENAME)
        else:
            # Mac / Linux - try afplay / aplay
            os.system(f"afplay '{reply_path}' 2>/dev/null || aplay '{reply_path}' 2>/dev/null || echo 'Play reply.wav manually'")
    except Exception as e:
        print(f"[WARN] Speak failed: {e}")

# --- 5. MAIN LOOP ---
def main():
    print("\n" + "="*50)
    print("CA VOICE AGENT READY")
    print("Try saying: 'Mujhe GST notice aaya hai'")
    print("Or: 'Mera ITR defective ho gaya hai'")
    print("Or: 'CA se baat karni hai'")
    print("Type 'exit' to quit, 'text' for text mode, 'mic' to switch microphone")
    print("="*50 + "\n")

    while True:
        try:
            if HAS_AUDIO:
                raw_choice = input("\nPress ENTER to speak (or type 'text' / 'mic' / 'exit'): ").strip()
                choice = raw_choice.lower()
                if choice == "exit":
                    break
                if choice == "mic":
                    choose_mic()
                    continue
                if choice == "text":
                    user_text = input("Type your message: ").strip()
                    if not user_text:
                        continue
                elif choice == "":
                    user_text = listen(duration=6)
                    if not user_text:
                        print("Kuch sunai nahi diya, dobara boliye.")
                        continue
                else:
                    user_text = raw_choice
            else:
                user_text = input("\nType your message (or 'exit'): ").strip()
                if user_text.lower() == "exit":
                    break
                if not user_text:
                    continue

            # Brain
            print("🤔 Thinking...")
            result = agent_app.invoke({"user_message": user_text})
            # Mouth
            speak(result["response"])

        except KeyboardInterrupt:
            print("\nBye!")
            break
        except Exception as e:
            print(f"[ERROR] {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
