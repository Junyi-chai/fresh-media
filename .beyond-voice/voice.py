"""The Beyond videos' narrator: Ming-3.0-tts 0.5b (MIT, github.com/inclusionAI), run on a CPU.

speak(text) gives one paragraph as 44.1 kHz samples; times(samples, sentences) says where each sentence starts and ends,
by lining the words up with the sound (wav2vec2). Whole paragraphs are spoken at once, so the voice carries on from one
sentence to the next as a person does, and the page still knows when each sentence begins.
"""
import os, sys, random
import numpy as np, torch, torchaudio
RATE = 44100
sys.path.insert(0, sys.argv[1])          # the folder with Ming's code
from ming_tts import MingTTS             # noqa: E402

from words import words, letters, align  # noqa: E402

class Voice:
    def __init__(self, model_path, name):
        self.tts, self.name = MingTTS(model_path, device='cpu', text_normalization=False), name
        assert self.tts.sample_rate == RATE, self.tts.sample_rate
        # QUANT (dit, all) keeps the weights in 8 bits, STEPS takes fewer steps for each bit of sound: both only for speed
        q, steps, net = os.environ.get('QUANT', ''), int(os.environ.get('STEPS') or 10), self.tts.model
        if q:
            for part in ['flowloss'] + (['model', 'linear_proj_audio'] if q == 'all' else []):
                setattr(net, part, torch.ao.quantization.quantize_dynamic(getattr(net, part), {torch.nn.Linear}, dtype=torch.qint8))
        flow, sample = net.flowloss, type(net.flowloss).sample
        if steps != 10: flow.sample = lambda *a, **k: sample(flow, *a, **{**k, 'steps': steps})
        b = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.asr, self.labels, self.asr_rate = b.get_model().eval(), {c: i for i, c in enumerate(b.get_labels())}, b.sample_rate

    def speak(self, text, seed=1895):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        w = self.tts.synthesize(task='IP', text=words(text), controls={'ip': self.name}, use_zero_spk_emb=True, raw_text=True)
        return w[0].numpy()

    def times(self, a, sentences): return align(self, a, sentences, RATE)
