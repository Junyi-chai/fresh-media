"""The narrator of the 3D films: a made-up voice (Linze's choice, 25 December 2026: "low and relaxed").

Nobody was copied. Qwen3-TTS VoiceDesign (Apache licence, free) made the voice up from a description (WHO['brit'] in
audition/say.py), and voice-a.mp3 is that first clip. Qwen3-TTS Base reads every film in the voice of that clip, so it is
the same person each time. Same interface as voice.py: speak(text, seed) and times(samples, sentences).
TEMPO tells it a little faster than the clip (Linze asked for quicker videos); the pitch does not change.
"""
import os, re, random, subprocess
import numpy as np, torch, torchaudio
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from qwen_tts import Qwen3TTSModel
from words import words, letters, align
RATE, HERE = 44100, os.path.dirname(os.path.abspath(__file__))
REF = "Okay, so this is a cat. And nobody drew it. There's no pen, no picture, nothing hiding in the computer. It's just a bunch of arrows, stuck end to end, all spinning. That's... kind of ridiculous, right? But here's the thing. Give me enough spinning arrows, and I can draw your dog. Your name. Your face, honestly. So how on earth does that work?"
class Voice:
    def __init__(self, model_path, name):
        self.tts, self.tempo = Qwen3TTSModel.from_pretrained(model_path, device_map='cpu', dtype=torch.float32), float(os.environ.get('TEMPO') or 1.08)
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', HERE + '/voice-a.mp3', '-ac', '1', '-ar', '24000', '/tmp/ref.wav'], check=True)
        self.prompt = self.tts.create_voice_clone_prompt(ref_audio='/tmp/ref.wav', ref_text=REF)
        b = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.asr, self.labels, self.asr_rate = b.get_model().eval(), {c: i for i, c in enumerate(b.get_labels())}, b.sample_rate
    @torch.inference_mode()
    def speak(self, text, seed=1895):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        w, sr = self.tts.generate_voice_clone(text=words(text), language='English', voice_clone_prompt=self.prompt, max_new_tokens=min(2000, 60 + len(text) * 2))
        a = np.asarray(w[0], dtype=np.float32).squeeze()
        r = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'f32le', '-ar', str(sr), '-ac', '1', '-i', '-', '-af', f'atempo={self.tempo}', '-ar', str(RATE), '-f', 'f32le', '-'], input=a.tobytes(), capture_output=True, check=True)
        return np.frombuffer(r.stdout, dtype=np.float32).copy()
    def times(self, a, sentences): return align(self, a, sentences, RATE)
