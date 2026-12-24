"""The Beyond videos' narrator: Ming-3.0-tts 0.5b (MIT, github.com/inclusionAI), run on a CPU.

speak(text) gives one paragraph as 44.1 kHz samples; times(samples, sentences) says where each sentence starts and ends,
by lining the words up with the sound (wav2vec2). Whole paragraphs are spoken at once, so the voice carries on from one
sentence to the next as a person does, and the page still knows when each sentence begins.
"""
import os, re, sys, random, unicodedata
import inflect, numpy as np, torch, torchaudio
RATE = 44100
sys.path.insert(0, sys.argv[1])          # the folder with Ming's code
from ming_tts import MingTTS             # noqa: E402

SAY = inflect.engine()
def number(m):
    t = m[0].replace(',', '')
    if t.endswith('th'): return SAY.number_to_words(SAY.ordinal(int(t[:-2])))
    if re.fullmatch(r'1[1-9]00', t): return SAY.number_to_words(int(t[:2])) + ' hundred'
    if t == m[0] and re.fullmatch(r'1[1-9]\d\d|20[1-9]\d', t): return SAY.number_to_words(int(t), group=2, zero='oh').replace(',', '')   # a year
    return SAY.number_to_words(t, andword='and').replace(',', '')
def words(text):
    return re.sub(r'\d+(?:,\d{3})*(?:\.\d+|th)?', number, text).replace('–', ', ').replace('…', ',').replace("L'Hopital", "L'Hôpital")

def letters(text):         # A to Z only, accents off: what the aligner knows
    return re.findall(r"[A-Z']+", unicodedata.normalize('NFD', words(text)).encode('ascii', 'ignore').decode().upper())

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

    @torch.inference_mode()
    def times(self, a, sentences):
        """[start, end] of each sentence in seconds, and how sure the alignment is (0 to 1) for each."""
        w = torchaudio.functional.resample(torch.from_numpy(a)[None], RATE, self.asr_rate)
        w = (w - w.mean()) / (w.std() + 1e-7)
        logp = torch.log_softmax(self.asr(w)[0], -1)
        ids, owner = [], []
        for i, s in enumerate(sentences):
            for word in letters(s):
                for c in word: ids.append(self.labels[c]); owner.append(i)
                ids.append(self.labels['|']); owner.append(-1)
        path, score = torchaudio.functional.forced_align(logp, torch.tensor([ids[:-1]], dtype=torch.int32), blank=0)
        spans = torchaudio.functional.merge_tokens(path[0], score[0].exp())
        sec = w.shape[1] / logp.shape[1] / self.asr_rate
        out, sure = [], []
        for i in range(len(sentences)):
            mine = [p for p, o in zip(spans, owner) if o == i]
            out.append([mine[0].start * sec, mine[-1].end * sec]); sure.append(float(np.mean([p.score for p in mine])))
        return out, sure
