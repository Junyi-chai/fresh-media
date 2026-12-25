# One passage read by one free voice model: python say.py <model> <out dir>. Only voices that come with a model, or that it makes up from a description: nobody is copied. The models to run are in the workflow.
import sys, os, re, json
import numpy as np, soundfile as sf
M, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
P = ["Okay, so this is a cat. And nobody drew it. There's no pen, no picture, nothing hiding in the computer.",
     "It's just a bunch of arrows, stuck end to end, all spinning. That's... kind of ridiculous, right?",
     "But here's the thing. Give me enough spinning arrows, and I can draw your dog. Your name. Your face, honestly. So how on earth does that work?"]
T = ' '.join(P)
WHO = {
  'brit': "A British man in his late twenties explaining something he loves to a friend across a kitchen table. Relaxed, quick, a bit amused, quiet laugh in the voice, natural pauses and little speed-ups. Recorded close to a good microphone. Not an announcer, not a presenter.",
  'aussie': "A young Australian woman in her twenties, bright and curious, chatting to a friend, talking fairly fast, playful, her pitch jumping about when something surprises her. Close microphone, casual, never like an advert.",
  'dry': "A middle-aged Irish man with a soft, slightly gravelly voice and a dry sense of humour, telling a story in a pub. Unhurried but lively, with real pauses. Close microphone, very natural.",
  'husky': "An American woman in her early thirties with a low, slightly husky voice, making a science video at home for friends. Casual, warm, a bit sarcastic, natural rhythm. Close microphone, not a commercial voice.",
  'kid': "A nineteen year old student with a light London accent, enthusiastic and a little breathless, explaining a cool trick to a classmate, informal, quick, laughing slightly.",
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
        for seed in (1, 2, 3):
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
elif M in ('chatterbox', 'turbo'):
    if M == 'turbo':
        from chatterbox.tts_turbo import ChatterboxTurboTTS as C; m = C.from_pretrained(device='cpu')
        t = [P[0], P[1].replace("That's...", "[chuckle] That's..."), P[2]]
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
    t = [P[0], P[1].replace("That's...", "That's... <chuckle>"), P[2]]
    tries(['leo', 'tara', 'dan', 'zoe', 'zac', 'leah'], lambda n, s: (join([one(n, x, s) for x in t], 24000), 24000))
elif M == 'pocket':
    from pocket_tts import TTSModel
    m = TTSModel.load_model()
    def f(n, s): return m.generate_audio(m.get_state_for_audio_prompt(n), T).numpy(), m.sample_rate
    tries(['alba', 'bill_boerst', 'caro_davy', 'peter_yearsley', 'stuart_bell', 'cosette', 'marius', 'javert'], f)
