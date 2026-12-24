"""The old voice (Kokoro af_heart) on the same paragraphs, to compare with."""
import json, sys, numpy as np, soundfile as sf
from kokoro import KPipeline
p = KPipeline(lang_code='a')
for x in json.load(open(sys.argv[1])):
    a = np.concatenate([np.asarray(r.audio) for r in p(' '.join(x['say']), voice='af_heart')]); sf.write(f"{sys.argv[2]}/Kokoro-para-{x['id']}.wav", a, 24000)
