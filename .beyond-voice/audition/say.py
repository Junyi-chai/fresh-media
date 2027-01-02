# One passage read by one free voice model: python say.py <model> <out dir>. Only voices that come with a model, or that it makes up from a description: nobody is copied. The models to run are in the workflow.
import sys, os, re, json
import numpy as np, soundfile as sf
M, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
P = ["Okay, so, grab a basketball, and just stick a tennis ball on top of it. And then... let go of both.",
     "The basketball does, like, a normal boring bounce. But the tennis ball? It goes flying. Way over your head.",
     "In the perfect version it goes nine times higher than where you dropped it. Nine! And you didn't plug anything in. So, hang on, where's all that energy coming from?"]
T = ' '.join(P)
WHO = {
  'mate': "A twenty year old guy on a voice call with his best friend, helping him with physics homework. Totally casual, slouched in a chair, mumbling a little, half laughing, uneven pace, words running together, real breaths. Phone-quality closeness, not a presenter, not a narrator, not acting.",
  'sis': "A twenty-two year old woman explaining homework to her little brother at the kitchen table. Relaxed, teasing, a bit tired, a small laugh now and then, pitch wandering naturally, real breaths and hesitations. Ordinary person, not a presenter, not an advert.",
  'tutor': "A friendly American man in his thirties thinking aloud while he writes on a board, like a maths tutor recording a quick video in his bedroom. Unpolished, soft, curious, he slows down when he thinks and speeds up when he gets it. Plain everyday voice, not a broadcaster.",
  'london': "A nineteen year old lad from London sending a voice note to a friend. Quick, cheeky, relaxed, swallowing some consonants, breath audible, amused. Completely informal, nothing like a narrator.",
  'yank': "A nineteen year old American college student talking to her roommate about something cool she just learnt. Casual, slightly husky, excited in bits, natural vocal fry, little pauses while she thinks. Not performing, not a commercial voice.",
}
def put(name, w, sr):
    w = np.asarray(w, dtype=np.float32).squeeze(); sf.write(f'{OUT}/{M}.{name}.wav', w, sr); print(name, round(len(w) / sr, 1), 's', flush=True)
def join(ws, sr, gap=.22):
    out = []
    for w in ws: out += [np.asarray(w, dtype=np.float32).squeeze(), np.zeros(int(sr * gap), np.float32)]
    return np.concatenate(out[:-1])
def tries(names, f):
    import torch
    for n in names:
        for seed in ((1,) if M in ('dia', 'csm') else (1, 2)):
            try: torch.manual_seed(seed); np.random.seed(seed); put(f'{n}.{seed}', *f(n, seed))
            except Exception as e: print('FAILED', n, seed, repr(e)[:300], flush=True)

if M in ('qwendesign', 'qwenvoices'):
    import torch; from qwen_tts import Qwen3TTSModel
    d = M == 'qwendesign'; m = Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-' + ('VoiceDesign' if d else 'CustomVoice'), device_map='cpu', dtype=torch.float32)
    def f(n, s):
        w, sr = m.generate_voice_design(text=T, language='English', instruct=WHO[n]) if d else m.generate_custom_voice(text=T, language='English', speaker=n, instruct='Chatting to a friend, relaxed, amused and curious, natural pauses, not presenting.')
        return w[0], sr
    tries(list(WHO) if d else ['Ryan', 'Aiden'], f)
elif M == 'voxcpm':
    from voxcpm import VoxCPM
    m = VoxCPM.from_pretrained('openbmb/VoxCPM2', load_denoiser=False, optimize=False, device='cpu')
    tries(list(WHO), lambda n, s: (m.generate(text=f'({WHO[n]}){T}', cfg_value=2.0, inference_timesteps=10), m.tts_model.sample_rate))
elif M == 'low':   # the voice Linze chose for the 3D films, and the same voice reading loosely
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import torch
    from qwen_tts import Qwen3TTSModel; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'voice_qwen.py'), encoding='utf8').read(); R = re.search(r'REF = "(.*?)"\n', src)[1]
    os.system(f"ffmpeg -nostdin -loglevel error -y -i {os.path.dirname(os.path.abspath(__file__))}/../voice-a.mp3 -ac 1 -ar 24000 /tmp/ref.wav")
    m = Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-Base', device_map='cpu', dtype=torch.float32)
    def f(n, s):
        w, sr = m.generate_voice_clone(text=T, language='English', ref_audio='/tmp/ref.wav', ref_text=R); return w[0], sr
    tries(['relaxed'], f)
elif M == 'csm':   # Sesame's conversation model, in two of its own made-up speakers
    import torch; from transformers import AutoProcessor, CsmForConditionalGeneration
    I = 'unsloth/csm-1b'; pr = AutoProcessor.from_pretrained(I); m = CsmForConditionalGeneration.from_pretrained(I, torch_dtype=torch.float32)
    def f(n, s):
        conv, ws = [], []
        for x in P:   # each sentence hears the ones before it, so the speaker stays the same
            c = conv + [{'role': n, 'content': [{'type': 'text', 'text': x}]}]
            i = pr.apply_chat_template(c, tokenize=True, return_dict=True); o = m.generate(**i, output_audio=True, max_new_tokens=200, do_sample=True, temperature=.8, depth_decoder_temperature=.8)
            a = np.asarray(o[0].float().cpu().numpy(), np.float32).squeeze(); ws.append(a); conv.append({'role': n, 'content': [{'type': 'text', 'text': x}, {'type': 'audio', 'path': a}]})
        return join(ws, 24000), 24000
    tries(['0', '1', '2', '3'], f)
elif M == 'dia':
    import torch; from transformers import AutoProcessor, DiaForConditionalGeneration
    I = 'nari-labs/Dia-1.6B-0626'; pr = AutoProcessor.from_pretrained(I); m = DiaForConditionalGeneration.from_pretrained(I, torch_dtype=torch.float32)
    def f(n, s):
        torch.manual_seed(int(n)); i = pr(text=['[S1] ' + P[0] + ' ' + P[1] + ' (laughs) ' + P[2]], padding=True, return_tensors='pt')
        o = pr.batch_decode(m.generate(**i, max_new_tokens=2600, guidance_scale=3.0, temperature=1.6, top_p=.9, top_k=45)); return o[0].float().cpu().numpy(), 44100
    tries(['11', '42'], f)
elif M in ('chatterbox', 'turbo'):
    if M == 'turbo':
        from chatterbox.tts_turbo import ChatterboxTurboTTS as C; m = C.from_pretrained(device='cpu')
        t = [P[0], P[1], P[2].replace("Nine!", "Nine! [chuckle]")]
        tries(['own'], lambda n, s: (join([m.generate(x).numpy() for x in t], m.sr), m.sr))
    else:
        from chatterbox.tts import ChatterboxTTS as C; m = C.from_pretrained(device='cpu')
        tries(['own', 'lively'], lambda n, s: (join([m.generate(x, exaggeration=.5 if n == 'own' else .75, cfg_weight=.5 if n == 'own' else .35).numpy() for x in P], m.sr), m.sr))
elif M == 'orpheus':
    import torch; from snac import SNAC; from llama_cpp import Llama; from huggingface_hub import hf_hub_download
    L = Llama(hf_hub_download('isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF', 'orpheus-3b-0.1-ft-q4_k_m.gguf'), n_ctx=4096, n_threads=4, verbose=False)
    sn = SNAC.from_pretrained('hubertsiuzdak/snac_24khz').eval()
    def one(v, x, seed):
        L.reset(); L.set_seed(seed); ids = [128259] + L.tokenize(f'{v}: {x}'.encode(), add_bos=True, special=False) + [128009, 128260, 128261, 128257]; got = []
        for t in L.generate(ids, temp=.6, top_p=.9, repeat_penalty=1.1, top_k=0):
            if t == 128258 or len(got) > 2400: break
            if t >= 128266: got.append(t - 128266)
        got = got[:len(got) // 7 * 7]; a, b, c = [], [], []
        for i in range(0, len(got), 7):
            q = [got[i + j] - 4096 * j for j in range(7)]
            if any(z < 0 or z > 4095 for z in q): continue
            a += [q[0]]; b += [q[1], q[4]]; c += [q[2], q[3], q[5], q[6]]
        with torch.inference_mode(): return sn.decode([torch.tensor([z]) for z in (a, b, c)]).numpy().squeeze()
    t = [P[0], P[1], P[2].replace("Nine!", "Nine! <chuckle>")]
    tries(['leo', 'tara', 'zac', 'leah'], lambda n, s: (join([one(n, x, s) for x in t], 24000), 24000))
elif M == 'pocket':
    from pocket_tts import TTSModel
    m = TTSModel.load_model()
    def f(n, s): return m.generate_audio(m.get_state_for_audio_prompt(n), T).numpy(), m.sample_rate
    tries(['alba', 'bill_boerst', 'caro_davy', 'peter_yearsley', 'stuart_bell', 'cosette', 'marius', 'javert'], f)
