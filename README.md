# Secunda: Controllable Autoregressive Generation for Adaptive Videogame Music

Secunda is a 48.5M-parameter causal transformer that generates EnCodec
tokens of 24 kHz music. It is conditioned frame by frame, through FiLM,
on two acoustic controls:

- **Tension**: frame RMS energy, normalised to [0, 1].
- **Combat score**: a weighted sum of five features of percussive,
  aggressive activity (percussive-energy ratio, percussive loudness,
  spectral centroid, dissonance proxy, note shortness) over a causal
  5-second window.

The model predicts the first eight EnCodec codebooks (Q0-Q7) with the
MusicGen delay pattern. It was trained on Slakh2100 and then adapted to
Skyrim and Witcher 3 soundtrack excerpts.

- Report: [`DLAIReport2026.pdf`](DLAIReport2026.pdf)
- Demo: <https://danbracs7.github.io/Adaptive-Secunda-Synth/> (see *Demo* below)

![Tension requested and measured around a step at 5 s](figures/fig1_control_adherence.png)

*The requested tension (dashed) steps from low to high at 5 s; the coloured
lines are the tension measured on the generated audio (mean of 24 clips per
model, 95% CI). The first second is the real prompt.*




## Model and data

- **Model** (`src/model.py`): 14 pre-norm Transformer layers with a causal
  mask (width 448, 8 heads, feed-forward 2304). Each position is the sum
  of the embeddings of the 8 delayed codebook IDs, a learned position
  embedding and an MLP of the controls; every codebook has its own output
  head, modulated by FiLM, (1 + γ)·h + β, with γ and β computed from the
  controls of the frame that codebook predicts.
- **Data** (`manifests/all_tracks.csv`): Slakh2100 mixtures encoded with
  EnCodec 24 kHz (75 frames/s): 1,229 training, 166 validation and 151
  test tracks, the test tracks taken from Slakh's own test split.
  Soundtracks: Skyrim 32 + 6 and Witcher 3 29 + 6 tracks (training +
  validation).
- **Training**: 20 random 10-s crops per track, batch 24, AdamW with
  warmup and cosine decay, cross-entropy averaged over the 8 codebooks
  with per-codebook weights.
- **Metric**: teacher-forced cross-entropy of each codebook on one fixed
  10-s crop of each of the 151 Slakh test tracks; the tables report the
  unweighted mean over Q0-Q7.

## Results at a glance

All numbers come from the executed notebooks and scripts listed below.

- **The model uses the controls (E1).** Replacing the real controls with
  those of another track raises the test cross-entropy by 0.87; almost
  all of the effect comes from tension.
- **The generated audio follows tension (E2).** On 288 generated clips,
  tension realises 95% (Slakh-FT) and 88% (OST-FT) of the requested
  change and follows a step within one frame. The combat score has a
  small effect, only at high tension.
- **Listening check (E3).** 20 blind A/B pairs drawn at random from the
  E2 clips, prompt removed, judged by three listeners (the author and two
  others). With matched loudness the tension contrast was not heard
  (10/24 answers), while the combat-score contrast at high tension was
  heard in 19/24 answers (7/8, 4/8 and 8/8 per listener; two-sided
  binomial p = 0.007 on the pooled answers, 12/16 and p = 0.08 without
  the author). Counts per block: `results/listening_test/summary.csv`.
- **What drives the fine-tuning gain (E4).** Two control runs attribute
  91% of the Baseline -> Slakh-FT improvement to the extra training, 21%
  to the larger dataset, and a cost of 12% to the new loss weights. They
  also revealed that the original training code reused the same crops in
  every epoch (notebook 08): the extra training also brings new crops,
  and the loss-weight step compares new with reused crops.

| Checkpoint | Training | Test cross-entropy (unweighted, 151 Slakh tracks) |
|---|---|---:|
| Baseline | 35,220 steps on 704 Slakh tracks | 5.26 |
| R1 (control run) | Baseline + 25,625 steps, same 704 tracks, Baseline loss weights | 4.99 |
| R2 (control run) | Baseline + 25,625 steps, 1,229 tracks, Baseline loss weights | 4.93 |
| Slakh-FT | Baseline + 25,625 steps, 1,229 tracks, new loss weights | 4.97 |
| OST-FT | Slakh-FT + 1,428 steps on the soundtrack excerpts | 5.05 |



## Demo

<https://danbracs7.github.io/Adaptive-Secunda-Synth/> is a small browser
scene: walk through a valley with the arrow keys, WASD or the on-screen
pad. Inside the enemy camp the game requests combat music (tension 0.77,
combat score 0.85), outside it exploration music (0.30, 0.21). The page
is `docs/index.html`, one self-contained file served by GitHub Pages.

Secunda does not generate in real time on a CPU (2.4 times the clip
duration with 6 threads, `results/benchmark_cpu.txt`), so the demo plays clips generated in advance by OST-FT and
crossfades between them: 1.5 s when the state changes, 0.5 s between
consecutive clips of the same state.

- Every clip continues 5 s of a Skyrim or Witcher 3 passage
  (`configs/demo_prompts.csv`), with the controls moving from the
  prompt's own level to the target in 1 s. Only the generated part is
  played: the soundtracks are under copyright and are never published.
- Exploration clips are 5 s of generated audio. Some combat clips are
  loops: since the quality seemed to drop with the distance
  from the prompt, four 3-s continuations of the same prompt (different
  seeds) are joined with 0.25-s equal-power crossfades into one 11.25-s
  loop.
- The clips were chosen by ear (4 exploration and 6 combat clips, out of
  the clips of 36 passages), so they show the better outputs, not the
  average one.
- A second section plays E2 clips of three Slakh2100 test prompts
  (CC BY 4.0, so their 1-s real prompt is kept): the same prompt and
  random numbers with low controls, high controls, and a tension step at
  5 s. These prompts were picked by a rule, not by ear: their measured
  tension change is the closest to the median of the 12 Slakh prompts
  of E2.

To rebuild the page (needs the OST-FT checkpoint and the soundtrack
tensors, which are not distributed, and the WAV files of notebook 05):

```bash
python src/demo_clips.py bank --settings base fine_t07       # 5-s clips
python src/demo_clips.py bank --settings base --generated-seconds 3 --takes 4 --loop --labels fight --tag 3s
python src/demo_review.py      # outputs/demo_bank/review.html: choose the clips, export demo_selection.csv
python src/demo_page.py        # docs/index.html
```

## Checkpoints and data

| What | Kaggle | License |
|---|---|---|
| Baseline | [secunda-slakh-60-epochs](https://www.kaggle.com/datasets/danielebracoloni/secunda-slakh-60-epochs) | CC BY 4.0 |
| Slakh-FT | [secunda-finetuned-on-slakh](https://www.kaggle.com/models/danielebracoloni/secunda-finetuned-on-slakh) | CC BY 4.0 |
| OST-FT | [secunda-finetuned-on-ost-v2](https://www.kaggle.com/models/danielebracoloni/secunda-finetuned-on-ost-v2) | CC BY-NC 4.0 |
| R1, R2 | [secunda-e4-control-runs](https://www.kaggle.com/datasets/danielebracoloni/secunda-e4-control-runs) | CC BY 4.0 |
| Slakh tensors | [slakh-tensors-final](https://www.kaggle.com/datasets/danielebracoloni/slakh-tensors-final) | CC BY 4.0 |

The Slakh tensors are derived from
[Slakh2100](http://www.slakh.com/) (Manilow et al., 2019, CC BY 4.0):
EnCodec tokens (32 codebooks, 75 frames/s) of the mixtures, with the
frame-aligned tension and combat-score curves.

The soundtrack tensors are encoded game music under copyright and are
**not** distributed. The parts of notebooks 02-05 that read them (OST
statistics, OST validation, OST-FT prompts) cannot be re-run without
them; their outputs are kept in the executed notebooks.

## Notebooks

Notebooks 00-08 are executed, keep their outputs and list their Kaggle
inputs in their first cell, except `06_e4_control_runs`, which is a
template: R1 and R2 use the same notebook with a different `RUN_NAME`,
and each took 18-20 hours on a T4 over two Kaggle sessions, so each
was executed in its own copy, `06_e4_control_runs_R1` and
`06_e4_control_runs_R2`, which keep their outputs. On Kaggle each
notebook clones this repository (branch `revision`, identical to `main`)
and imports the code from `src/`; paths are resolved by `src/paths.py`,
except a few extra inputs of notebooks 00 and 02, which have their own
`SECUNDA_*` variables. The training notebooks in `archive/` ran over several
Kaggle sessions with checkpoint resume, so their outputs were not kept;
notebook 00 shows the training history stored in the checkpoints.

| Notebook | Content | Report |
|---|---|---|
| `00_checkpoint_provenance` | Identity and training configuration of every checkpoint | Method |
| `01_eval_teacher_forced` | Per-codebook test cross-entropy of Baseline, Slakh-FT, OST-FT | Table 1, appendix |
| `02_control_statistics_audit` | Distributions of the controls, normalisation checks | Method, appendix |
| `03_generation_smoke_test` | Generation check: logits equal to teacher forcing, speed | Method |
| `04_condition_ablation` | E1: zeroed, constant, shuffled and swapped controls | Section 4, appendix |
| `05_control_adherence` | E2: controls measured on 288 generated clips | Section 4, Figure 1, appendix |
| `06_e4_control_runs` (`_R1`, `_R2`) | E4: training and test evaluation of the control runs | Section 4, Table 1 |
| `07_e4_decomposition` | E4: decomposition with bootstrap confidence intervals | Section 4, appendix |
| `08_e4_crop_reuse` | E4: crops reused by the original training notebooks | Section 4, appendix |
| `archive/` | Notebooks that built the tensors, trained the checkpoints and ran the original evaluation, kept as they were run; `src/` re-implements the parts the experiments use | - |

Scripts outside the notebooks:

- `src/listening_test.py`: builds the blind listening page (E3) and
  analyses the answers in `results/listening_test/responses/` into
  `results/listening_test/summary.csv`.
- `src/report_figures.py`: the figures of the report (`figures/`), drawn
  from the files in `results/`.
- `src/demo_clips.py`: generates the demo clips from the passages in
  `configs/demo_prompts.csv`, as single takes or as loops of short takes.
- `src/demo_review.py`: local review page to choose the demo clips by ear
  (it plays the game-music prompts, so it is never published).
- `src/demo_page.py`: builds the demo page `docs/index.html`.
- `src/prompt_candidates.py`: stored controls of the demo passages and
  Slakh prompt candidates.
- `src/benchmark_generation.py`: generation speed with and without the
  key/value cache (on 6 CPU threads: 2.4 and 28 times the clip duration,
  `results/benchmark_cpu.txt`).
- `src/build_manifest.py`, `src/validate_manifest.py`,
  `src/check_manifest.py`: build the track list and check that train,
  validation and test are disjoint and that the 800-track splits are
  unchanged.

## Repository structure

```text
src/          model, data, controls, generation, training loop, experiments, demo
src/archive/  earlier scripts (previous generator, data and codec checks), not used by the notebooks
tests/        tests of the code (no GPU or checkpoint needed)
notebooks/    executed notebooks 00-08; archive/ with the notebooks that built the tensors and trained the checkpoints
configs/      normalisation statistics, excluded tensors, preprocessing configuration, demo passages
manifests/    track list with train / validation / test split (all_tracks.csv; older versions kept for the earlier splits)
csv/          per-track feature tables, used to check configs/norm_stats.json (notebook 02, src/verify_norm_stats.py)
results/      tables and figures written by the notebooks and scripts
figures/      figures of the report
docs/         demo page (GitHub Pages)
```

## Running locally

Python 3.11 or later:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

With uv, the same environment is created with `uv venv` followed by
`uv pip install -r requirements.txt`.

Run the tests from the repository root (Git Bash or any POSIX shell):

```bash
for test in tests/test_*.py; do python "$test"; done
```

Local data and checkpoints go where `src/paths.py` expects them
(`datasets/slakh_final_1395_tensors/{train,test}/`, `checkpoints/`); any
single path can be overridden with an environment variable
`SECUNDA_<NAME>`, for example `SECUNDA_CKPT_OST_FT`. To use the public
data, download the Kaggle inputs listed under *Checkpoints and data*:
the contents of `slakh-tensors-final` (`train/`, `test/`) go in
`datasets/slakh_final_1395_tensors/`, the checkpoint files, with their
original names, in `checkpoints/`.

- **Training**: `notebooks/06_e4_control_runs.ipynb` (set `RUN_NAME`)
  trains with `src/training_loop.py`.
- **Generation**: a 10-s clip from a 1-s prompt of a Slakh test track,
  run from the repository root (the first call downloads the EnCodec
  weights):

```python
import sys
sys.path.insert(0, "src")

from paths import get_path
from training_utils import load_checkpoint_model
from generation import (constant_control, with_prompt_controls, load_prompt,
                        generate_codes, load_codec, decode_codes, save_wav)

model, _ = load_checkpoint_model(get_path("ckpt_slakh_ft"), "cpu")
prompt, prompt_tension, prompt_combat = load_prompt(
    get_path("slakh_test") / "test_003.pt", start_frame=0, prompt_frames=75)

frames = 75 * 10                                    # 10 s at 75 frames/s
tension = with_prompt_controls(constant_control(0.77, frames), prompt_tension)
combat = with_prompt_controls(constant_control(0.85, frames), prompt_combat)
codes = generate_codes(model, prompt, tension[None], combat[None], seed=0)
save_wav("clip.wav", decode_codes(load_codec("cpu"), codes)[0])
```

## Limitations

The generated audio still contains artefacts and longer continuations
tend to repeat themselves; at 6 kbps the codec itself limits fidelity.
Tension acts mostly as a loudness control, while the combat score has a
small effect, only at high tension. A small listening check (three
listeners, E3) heard that effect, but not the tension contrast once
loudness was matched. Generation runs slower than real time on a CPU,
so the demo plays pre-generated clips.

## Earlier version

The version submitted in September 2026 is tagged
[`submission-v1`](https://github.com/DanBracs7/Adaptive-Secunda-Synth/tree/submission-v1);
its checkpoints CP3, CP1 and CP2 are the Baseline, Slakh-FT and OST-FT
above (the losses it reported are weighted; Table 5 of the report gives
both).
