# Counts what can be counted in each clip: wrong words, how much the pitch moves, pace, pauses. Makes the MP3s. python measure.py <in> <out>
import sys, os, re, glob, json, subprocess
import numpy as np, librosa, jiwer
from faster_whisper import WhisperModel
I, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True); w = WhisperModel('medium.en', device='cpu', compute_type='int8')
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'say.py'), encoding='utf8').read(); T = ' '.join(re.findall(r'"([^"\n]*)"', re.search(r'P = \[(.*?)\]\n', src, re.S)[1]))
norm = lambda s: re.sub(r'[^a-z ]', '', re.sub(r'\[.*?\]', '', s.lower().replace("'", '').replace('-', ' '))).split(); out = {}
for f in sorted(glob.glob(I + '/**/*.wav', recursive=True)):
    n = os.path.basename(f)[:-4]
    try:
        y, sr = librosa.load(f, sr=16000); y, _ = librosa.effects.trim(y, top_db=38); segs, _ = w.transcribe(y, beam_size=5); said = ' '.join(s.text for s in segs)
        f0, v, _ = librosa.pyin(y, fmin=60, fmax=450, sr=sr); p = f0[v & ~np.isnan(f0)]; st = 12 * np.log2(p / np.median(p)); gaps = librosa.effects.split(y, top_db=34); pa = [(b[0] - a[1]) / sr for a, b in zip(gaps, gaps[1:]) if b[0] - a[1] > .12 * sr]
        out[n] = dict(s=round(len(y) / sr, 1), wer=round(jiwer.wer(' '.join(norm(T)), ' '.join(norm(said)) or 'x'), 3), hz=round(float(np.median(p))), move=round(float(np.percentile(st, 95) - np.percentile(st, 5)), 1), pauses=len(pa), longest=round(max(pa or [0]), 2), said=said.strip())
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f, '-af', 'silenceremove=start_periods=1:start_threshold=-45dB,loudnorm=I=-17:TP=-1.5', '-ar', '44100', '-ac', '1', '-b:a', '112k', f'{O}/{n}.mp3'], check=True)
        print(n, {k: v for k, v in out[n].items() if k != 'said'}, flush=True)
    except Exception as e: print('FAILED', n, repr(e)[:200], flush=True)
json.dump(out, open(O + f"/measures-{os.environ.get('RUN', '0')}.json", 'w'), indent=1)
