# For Week 1, we use a simple approach: record 5 sec audio -> transcribe
# Install: pip install faster-whisper sounddevice soundfile

import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel

print("Boliye... 5 second record ho raha hai")
sr = 16000
audio = sd.rec(int(5 * sr), samplerate=sr, channels=1, dtype="float32")
sd.wait()
sf.write("test.wav", audio, sr)

model = WhisperModel("small", device="cpu", compute_type="int8")
segments, _ = model.transcribe(audio.reshape(-1), language="hi")
text = " ".join([s.text for s in segments])
print(f"YOU SAID: {text}")

# Now send to LangGraph
from graph import app
result = app.invoke({"phone": "9876543210", "user_message": text})
print(f"AGENT: {result['response']}")