"""How the trial sounds, in numbers: word errors (Whisper), predicted listener score (UTMOS) and how much the pitch moves."""
import glob, json, os, re, sys
import librosa, numpy as np, torch
from faster_whisper import WhisperModel
from jiwer import wer
T, OUT = {x['id']: ' '.join(x['say']) for x in json.load(open(sys.argv[1]))}, sys.argv[2]
W = WhisperModel('small.en', device='cpu', compute_type='int8')
mos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)
norm = lambda s: re.sub(r"[^a-z' ]+", ' ', s.lower()).split()
R = []
for f in sorted(glob.glob(OUT + '/*.wav')):
    n = os.path.basename(f)[:-4]; text = next(t for i, t in T.items() if n.endswith(i))
    a, r = librosa.load(f, sr=16000); heard = ' '.join(s.text for s in W.transcribe(f, language='en')[0])
    p = librosa.pyin(a, fmin=60, fmax=400, sr=16000)[0]; p = p[~np.isnan(p)]
    R.append({'f': n, 'mos': round(float(mos(torch.from_numpy(a)[None], 16000)), 2), 'wer': round(wer(' '.join(norm(text)), ' '.join(norm(heard)) or 'x'), 3),
              'pitch': round(float(np.std(12 * np.log2(p / np.median(p)))), 2), 'heard': heard})
    print(R[-1], flush=True)
json.dump(R, open(OUT + f"/{os.environ.get('TAG', '')}measure.json", 'w'), indent=0)
