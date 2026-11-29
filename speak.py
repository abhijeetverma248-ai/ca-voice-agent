# speak.py - No piper.exe needed
from piper import PiperVoice
import wave

# Load voice once
voice = PiperVoice.load("voices/hi_IN-pratham-medium.onnx")

def speak(text, output="reply.wav"):
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(voice.config.sample_rate)
        voice.synthesize_wav(text, wav_file)
    print(f"Saved: {output} - Play it to hear")
    return output

# Test (use Devanagari Hindi so hi_IN-pratham-medium speaks native Hindi phonemes)
if __name__ == "__main__":
    speak("नमस्ते, आपका जीएसटी नोटिस का टिकट बना दिया गया है।")