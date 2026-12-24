"""Speaks a few paragraphs with each voice, sentence by sentence and as whole paragraphs, and measures them."""
import json, os, subprocess, time
import numpy as np, soundfile as sf
from voice import Voice, RATE
import sys
T, OUT = json.load(open(sys.argv[3])), sys.argv[4]; os.makedirs(OUT, exist_ok=True); R = []
TAG = os.environ.get('TAG', '')
for name in os.environ.get('VOICES', 'UK_George US_Emma UK_Charlotte').split():
    v = Voice(sys.argv[2], name)
    for x in T:
        for mode in os.environ.get('MODES', 'para each').split():
            t = time.time()
            if mode == 'para':
                a = v.speak(' '.join(x['say'])); say = a
            else:
                gap = np.zeros(int(.3 * RATE), 'float32'); a = np.concatenate([y for s in x['say'] for y in (v.speak(s), gap)])
            took = time.time() - t; f = f"{TAG}{name}-{mode}-{x['id']}"; sf.write(f'{OUT}/{f}.wav', a, RATE)
            tm, sure = v.times(a, x['say'])
            R.append({'f': f, 'sec': round(len(a) / RATE, 2), 'took': round(took, 1), 'times': [[round(p, 2) for p in q] for q in tm], 'sure': [round(q, 2) for q in sure]})
            print(R[-1], flush=True)
    del v
json.dump(R, open(f'{OUT}/{TAG}speed.json', 'w'), indent=0)
