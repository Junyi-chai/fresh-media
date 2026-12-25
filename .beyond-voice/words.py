"""How numbers are read, and where each sentence is in a recording. Used by both voices."""
import re, unicodedata
import inflect, numpy as np, torch, torchaudio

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

@torch.inference_mode()
def align(self, a, sentences, RATE):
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
