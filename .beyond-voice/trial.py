"""Speaks a few paragraphs with each voice, sentence by sentence and as whole paragraphs, and measures them."""
import json, os, subprocess, time
import numpy as np, soundfile as sf
from voice import Voice, RATE
import sys
T, OUT = json.load(open(sys.argv[3])), sys.argv[4]; os.makedirs(OUT, exist_ok=True); R = []
for name in ('UK_George', 'US_Emma', 'UK_Charlotte'):
    v = Voice(sys.argv[2], name)
    for x in T:
        for mode in ('para', 'each'):
            t = time.time()
            if mode == 'para':
                a = v.speak(' '.join(x['say'])); say = a
            else:
                gap = np.zeros(int(.3 * RATE), 'float32'); a = np.concatenate([y for s in x['say'] for y in (v.speak(s), gap)])
            took = time.time() - t; f = f"{name}-{mode}-{x['id']}"; sf.write(f'{OUT}/{f}.wav', a, RATE)
            tm, sure = v.times(a, x['say'])
            R.append({'f': f, 'sec': round(len(a) / RATE, 2), 'took': round(took, 1), 'times': [[round(p, 2) for p in q] for q in tm], 'sure': [round(q, 2) for q in sure]})
            print(R[-1], flush=True)
    del v
json.dump(R, open(f'{OUT}/speed.json', 'w'), indent=0)
