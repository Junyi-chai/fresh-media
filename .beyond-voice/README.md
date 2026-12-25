# The voice of Fresh's Beyond videos

Records the narration of the Beyond films, the long lessons and the two Riemann films with `UK_George`, a voice built into
Ming-3.0-tts 0.5b (free, MIT licence), on GitHub's machines. How to use it is in the Fresh repo, `.beyond-narration/README.md`.

- `plan.json`: what to record, written by Fresh's `plan.mjs`. Pushing it starts **Beyond voice**.
- `pilot.json`: a few videos to record again. Pushing it starts **Beyond voice again**, which saves nothing by itself.
- `save.txt`: a run's number. Pushing it starts **Beyond voice save**, which commits that run's MP3s and timing files.
  Save the newest run last, as each save writes over the one before.
- `made/json/`: the timing files, in Fresh's folders. `made/report-*.json`: what was asked and heard in every take.

The workflows run only on the branch named in them; change it there to record on another.

## The 3D films

`cine.json` (written by Fresh's `plan.mjs … --cine`) lists the 3D films to record. Pushing it starts **Beyond voice, 3D films**,
in a different voice: a made-up one, chosen by Linze by ear on 25 December 2026 (`voice-a.mp3`, `voice_qwen.py`). Then save the run
with `save.txt` as above; the MP3s go to `beyond/audio/cine/`.
