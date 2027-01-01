"""Records one share of plan.json: python record.py <Ming's code> <model> <plan.json> <out folder> <share> <shares>

Each scene's sentences are spoken together, up to about 300 letters at a time. Every take is checked: the words are lined
up with the sound, Whisper writes down what it hears, and a take that drops, adds or garbles words is spoken again (four
goes, the best is kept and listed in the report). Then the scenes are laid out, evened to -16 LUFS and saved as one
MP3 per video, with <id>.json beside it: how long each scene lasts and when each sentence is said.
"""
import json, os, re, subprocess, sys, time
import numpy as np, soundfile as sf
from faster_whisper import WhisperModel
from jiwer import cer
if os.environ.get('ENGINE') == 'qwen': from voice_qwen import Voice, RATE, words, letters
else: from voice import Voice, RATE, words, letters
VOICE, PLAN, OUT, ME, N = os.environ['VOICE'], json.load(open(sys.argv[3])), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
LIMIT, GOES, MAX_GAP = 300, 5, .85
KIND = {'long': dict(lead=.25, gap=.26, tail=.45, title=.8, max=.7), 'video': dict(lead=.30, gap=.34, tail=.55, title=.85), 'cine': dict(lead=.2, gap=.2, tail=.35, title=.85, max=.6), 'film': dict(lead=.6, gap=.55, tail=.9, line=2.6), 'intro': dict(lead=.6, gap=.85, tail=1.4, line=2.6)}
size = lambda v: sum(len(s) for c in v['scenes'] for s in c['say'])
shares = [[0, []] for _ in range(N)]
for v in sorted(PLAN, key=size, reverse=True):
    b = min(shares, key=lambda q: q[0]); b[0] += size(v); b[1].append(v)
MINE = shares[ME][1]
V, W = Voice(sys.argv[2], VOICE), WhisperModel('small.en', device='cpu', compute_type='int8')
LETTERS = {'ex': 'x', 'why': 'y', 'tea': 't', 'tee': 't', 'see': 'c', 'sea': 'c', 'are': 'r', 'you': 'u', 'be': 'b', 'bee': 'b', 'pie': 'pi', 'to': 'two', 'too': 'two', 'for': 'four', 'won': 'one', 'sine': 'sin', 'sign': 'sin', 'co': 'cos', 'ok': 'okay', 'nought': 'zero', 'naught': 'zero'}
def plain(s):         # words to compare, however Whisper happens to write them (2x, dy, L'Hôpital)
    s = re.sub(r'\b([a-z0-9]|[a-z]\d|\d[a-z]|\d\d)-(?=[a-z0-9]{1,2}\b)', r'\1 minus ', s.lower())
    s = re.sub(r'(\d)([a-z])', r'\1 \2', s).replace('=', ' equals ').replace('+', ' plus ').replace('%', ' percent ').replace('-', ' ').replace('π', ' pi ').replace('²', ' squared ').replace('√', ' root ').replace('/', ' over ')
    return [LETTERS.get(w, w) for w in re.findall('[a-z]+', ' '.join(letters(s)).lower().replace("'", ''))]
def heard(a):
    sf.write('/tmp/take.wav', a, RATE); return ' '.join(s.text for s in W.transcribe('/tmp/take.wav', language='en', beam_size=1, condition_on_previous_text=False)[0])
def loud(a):          # the same level for every take
    hop = 1024; e = np.sqrt(np.mean(a[:len(a) // hop * hop].reshape(-1, hop) ** 2, 1)); return a * (.1 / (np.sqrt(np.mean(e[e > .1 * e.max()] ** 2)) + 1e-9))
def edges(a):         # where the voice starts and stops, with 40 ms to spare
    on = np.flatnonzero(np.abs(a) > .008); p = int(.04 * RATE)
    return (max(0, on[0] - p), min(len(a), on[-1] + p)) if len(on) else (0, len(a))
REPORT = []
def off(want, got):   # share of the letters that differ, blind to where words are split (d y or dy)
    return cer(''.join(want), ''.join(got) or '-')
def take(say, video):
    """A list of (samples, natural gap after it) for the sentences in say."""
    text, want, best = ' '.join(s if s[-1] in '.?!,;:' else s + ',' for s in say), plain(' '.join(say)), None
    for go in range(GOES):
        a = loud(V.speak(text, 1895 + go))
        try: t, sure = V.times(a, say)
        except RuntimeError as e: print('take too short for its words:', text[:60], e, flush=True); continue
        h = heard(a); e = off(want, plain(h))
        rate = len(text) / (t[-1][1] - t[0][0] + .01); extra = edges(a)[1] / RATE - t[-1][1]
        bad = e + max(0, .55 - min(sure)) + (1 if extra > .9 or not 7 < rate < 26 else 0)
        if best is None or bad < best[0]: best = (bad, a, t, dict(video=video, text=text, heard=h, off=round(e, 2), sure=round(min(sure), 2), rate=round(rate, 1), extra=round(extra, 2), goes=go + 1))
        if bad <= max(.06, 2.5 / len(''.join(want))): break
    if best is None or (len(say) > 1 and best[3]['sure'] < .65):      # still skipping words: speak it in two halves
        h = (len(say) + 1) // 2
        if len(say) > 1: return take(say[:h], video) + take(say[h:], video)
    bad, a, t, r = best; r['goes'] = go + 1; r['bad'] = round(bad, 2); REPORT.append(r)
    cuts = [0]
    for (_, e), (s, _) in zip(t, t[1:]):           # cut where it is quietest between two sentences
        lo, hi = int((e - .03) * RATE), int(max(s + .03, e + .05) * RATE); w = np.convolve(np.abs(a[lo:hi]), np.ones(882) / 882, 'same'); cuts.append(lo + int(np.argmin(w)))
    cuts.append(len(a)); out, last = [], None
    for i in range(len(say)):
        p = a[cuts[i]:cuts[i + 1]]; b, e = edges(p); q = p[b:e].copy(); f = min(220, len(q) // 2); q[:f] *= np.linspace(0, 1, f); q[-f:] *= np.linspace(1, 0, f)
        if last is not None: out[-1][1] = (cuts[i] + b - last) / RATE
        last = cuts[i] + e; out.append([q, 0])
    return out
def scene(c, k, video):
    groups = []
    for s in c['say']:
        if groups and len(' '.join(groups[-1])) + len(s) < LIMIT: groups[-1].append(s)
        else: groups.append([s])
    at, spans, clips = k['lead'], [], []
    for g in groups:
        for a, gap in take(g, video):
            clips.append((at, a)); end = at + len(a) / RATE; spans.append([round(at, 3), round(end, 3)])
            at = max(end + min(k.get('max', MAX_GAP), max(k['gap'], gap)), spans[-1][0] + k.get('line', 0))
    end = spans[-1][1] if spans else .3
    n = max(1.2, end + (max(k['tail'], c['min']) if c.get('min') else k['title'] if c.get('title') else k['tail'] + c.get('hold', 0)))
    buf = np.zeros(round(n * RATE), 'float32')
    for t, a in clips: i = round(t * RATE); a = a[:len(buf) - i]; buf[i:i + len(a)] += a
    return buf, spans
def save(track, mp3):
    wav = '/tmp/track.wav'; sf.write(wav, track, RATE); pre = 'highpass=f=60'
    r = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-i', wav, '-af', pre + ',loudnorm=I=-16:TP=-2.5:LRA=11:print_format=json', '-f', 'null', '-'], capture_output=True, text=True).stderr
    m = json.loads(re.search(r'\{[^{}]*"input_i"[^{}]*\}', r)[0])
    af = f"{pre},loudnorm=I=-16:TP=-2.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true,alimiter=limit=0.7:attack=5:release=60:level=0"
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', wav, '-af', af, '-map_metadata', '-1', '-ac', '1', '-ar', '32000', '-c:a', 'libmp3lame', '-b:a', '48k', mp3], check=True)
print(f'share {ME + 1} of {N}: {len(MINE)} videos, {sum(map(size, MINE))} letters', flush=True)
def record(v):
    t0, k = time.time(), KIND[v['kind']]; made = [scene(c, k, v['id']) for c in v['scenes']]; track = np.concatenate([b for b, _ in made])
    mp3 = f"{OUT}/mp3/{v['mp3']}"; os.makedirs(os.path.dirname(mp3), exist_ok=True); save(track, mp3)
    d, s = [round(len(b) / RATE, 3) for b, _ in made], [x for _, x in made]; name = VOICE if os.environ.get('ENGINE') else f'Ming-3.0-tts {VOICE}'
    j = {'sig': v['sig'], 'voice': name, 'd': d, 's': s} if v['kind'] in ('video', 'cine', 'long') else {'v': 1, 'voice': name, 'sig': v['sig'], 'd': d, 'c': [[p[0] for p in x] for x in s]}
    f = f"{OUT}/json/{v['json']}"; os.makedirs(os.path.dirname(f), exist_ok=True); open(f, 'w').write(json.dumps(j, separators=(',', ':')) + '\n')
    json.dump(REPORT, open(f'{OUT}/report-{ME}.json', 'w'), indent=0)
    print(f"{v['id']}: {len(track) / RATE / 60:.1f} min in {time.time() - t0:.0f} s", flush=True)
made = 0
for v in MINE:
    try: record(v); made += 1
    except Exception as e: print(f"{v['id']}: FAILED {e!r}", flush=True)
if MINE and not made: raise SystemExit('nothing was recorded')
