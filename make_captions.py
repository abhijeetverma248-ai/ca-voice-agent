# make_captions.py - Generate .srt captions offline, no CapCut needed
import sys

import av
import numpy as np
from faster_whisper import WhisperModel

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Find your OBS video file name - change this to your actual file
VIDEO_FILE = "ca_voice_agent.mp4"  # <-- Change this
# If your video is .mkv, change to .mkv

# If you only have audio, use .wav file instead
# VIDEO_FILE = "your_audio.wav"


def load_audio_16k(path: str, sampling_rate: int = 16000) -> np.ndarray:
    """Decode audio from video/audio file to 16 kHz mono float32 (bypasses PyAV 19 / faster-whisper metadata_errors bug)."""
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=sampling_rate)
    chunks = []
    with av.open(path, mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in {path}")
        stream = audio_streams[0]
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.clip(np.concatenate(chunks).astype(np.float32), -1.0, 1.0)


WHISPER_PROMPT = (
    "नमस्ते, यह सीए वॉइस एजेंट है। जीएसटी नोटिस, जीएसटीआर-1 और जीएसटीआर-3बी में अंतर है। "
    "नोटिस की पीडीएफ, आईटीआर डिफेक्टिव, इनकम टैक्स फाइलिंग स्टेटस, सीए सर से बात करनी है, कॉल करेंगे।"
)

print("Loading Whisper...")
model = WhisperModel("small", device="cpu", compute_type="int8")

print(f"Decoding audio from {VIDEO_FILE}...")
audio = load_audio_16k(VIDEO_FILE)

print(f"Transcribing {VIDEO_FILE} ({len(audio) / 16000:.1f}s)...")
segments, info = model.transcribe(
    audio,
    language="hi",
    beam_size=5,
    vad_filter=True,
    initial_prompt=WHISPER_PROMPT,
    condition_on_previous_text=False,
    word_timestamps=False,
)

# Create .srt file
def format_time(seconds):
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

with open("captions.srt", "w", encoding="utf-8") as f:
    for i, seg in enumerate(segments, 1):
        start = format_time(seg.start)
        end = format_time(seg.end)
        text = seg.text.strip()
        f.write(f"{i}\n{start} --> {end}\n{text}\n\n")
        print(f"{i}: {text}")

print("\nDone! Created captions.srt")
print("Now import this file into CapCut: Text -> Import Subtitles -> Select captions.srt")