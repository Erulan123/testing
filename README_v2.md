# Vocal-to-MIDI: fine-tuning YourMT3+ on singing

[![CI](https://github.com/Erulan123/GEN_AI_project/actions/workflows/ci.yml/badge.svg)](https://github.com/Erulan123/GEN_AI_project/actions/workflows/ci.yml)

MSGAI 2026 course project, Group 8: Elise Høimyr, Jue Wang and Erulan Ibraimov.

You sing a melody, and the model writes the notes as a MIDI file that you can open and edit in any music software. We
started from [YourMT3+](https://huggingface.co/spaces/mimbres/YourMT3), an open model that transcribes all kinds of
music, and made it better and faster on singing.

> **Main result:** on amateur singers, a user has to fix **17 notes per minute of audio instead of 29**. The score goes
> from 0.722 to **0.836** (1 is perfect). All our transcriptions and scores are in `outputs/`, so you can look at the
> results without running anything.

![The same passage before and after training](GEN_AI_project/outputs/fine_tuning/figures/13_n20emv2_example.png)

*The same passage before and after training. Blue is what a person labelled, orange is what the model wrote.*

## 1. Overview

Finding the pitch of a voice is easy, any tuner can do it. The hard part is deciding where each note starts and stops:
singers slide between notes, use vibrato, and often repeat a note without a clear break. This is why even good models
leave a lot of mistakes to fix by hand.

The project is for songwriters and producers who want to sing an idea and edit it right away. The input is one voice
without instruments. The output is a list of notes, each with a pitch, a start and an end.

We asked two questions:

1. Can we make YourMT3+ better at singing, and which part of the model should we train?
2. Can we make it faster without losing quality?

## 2. What we did

- **Fine-tuning:** we trained the model on 8.3 hours of English singing and compared four ways of doing it, from small
  add-ons (LoRA) to training the whole model.
- **Overlapping pieces:** the model reads the audio in pieces of about 2 seconds and often misses notes next to a cut.
  We transcribe every song twice with the cuts in different places, then keep the best part of each.
- **Faster transcription:** smaller numbers (16-bit), more pieces at once and skipping silence make it 2.5 times faster.
- **Wide testing:** six test sets in four languages, from children to flamenco singers, with significance tests and a
  comparison with four other systems.
- **Practical score:** besides the usual scores, we count how many corrections a user would need per minute of audio.

## 3. Results

The main score is **COnP**: a note is correct if it has the right pitch and starts within 50 ms of the right moment.
"Ours" is the fully fine-tuned model with overlapping pieces. Bold means that the improvement is statistically
significant.

| Test set | Who is singing | COnP: original → ours | Corrections per minute: original → ours |
|---|---|---|---|
| N20EMv2 | amateurs, in English | 0.722 → **0.836** | 29.3 → **16.8** |
| CSD English | a professional, in English | 0.734 → **0.807** | 36.4 → **24.4** |
| ISMIR2014 | untrained adults and children | 0.707 → **0.810** | 44.3 → **29.3** |
| TONAS | flamenco singers | 0.292 → **0.334** | 132.9 → **123.5** |
| Opencpop | pop in Mandarin | 0.691 → 0.702 | 53.5 → 47.9 |
| CSD Korean | the same professional, in Korean | 0.826 → 0.803 | 25.8 → 25.7 |

### Which part of the model should we train?

| What we train | Trained weights | Training time | COnP on N20EMv2 |
|---|---|---|---|
| Nothing (original model) | 0 | – | 0.722 |
| LoRA, rank 4 | 0.3 M | 71 min | 0.789 |
| LoRA, rank 16 | 1.2 M | 71 min | 0.791 |
| Only the decoder (the part that writes the notes) | 26 M | 56 min | 0.780 |
| The whole model | 47 M | 91 min | **0.809** |

Training the whole model works best. But LoRA rank 4 gets most of the gain with 160 times fewer trained weights.

### Why do overlapping pieces help?

About one in four notes that start just before a cut goes missing, and training doesn't fix it:

![Notes that start just before a cut are often missed](GEN_AI_project/outputs/final/figures/26_missed_at_piece_borders.png)

With overlapping pieces, this drops from 26.6% to **1.6%**. Over all test sets, the model misses 656 notes instead of
1,050 (out of 31,220). It needs no extra training.

### How fast is it?

| Setting (RTX 5080) | Time per minute of audio | GPU memory | COnP on CSD English |
|---|---|---|---|
| Original | 2.01 s | 1.5 GB | 0.787 |
| Fast | **0.79 s** | 6.9 GB | 0.791 |

Both rows use our fine-tuned model with one pass. Even two fast passes take less time than one original pass.

### More plots (click to open)

<details>
<summary>Corrections per minute, before and after training</summary>

This shows the effect of training alone, without overlapping pieces.

![Corrections per minute of audio, before and after training](GEN_AI_project/outputs/final/figures/27_edits_per_minute.png)

</details>

<details>
<summary>Comparison with other systems on the ISMIR2014 benchmark</summary>

We scored all systems with the same script. The plot shows our model with one pass (0.780). With overlapping pieces it
reaches 0.810. The three published systems are from 2014 or earlier, and Basic Pitch is made for any instrument, not
only for the voice.

![Comparison on the ISMIR2014 benchmark](GEN_AI_project/outputs/final/figures/25_ismir2014_benchmark.png)

</details>

<details>
<summary>All models on all test sets</summary>

One pass each, with 95% confidence intervals.

![Scores of all models with confidence intervals](GEN_AI_project/outputs/final/figures/24_quality_with_intervals.png)

</details>

### What didn't work

- **A training loss that forgives small timing errors:** better on flamenco, worse on two other test sets.
- **Moving note starts to the nearest loud attack:** note starts got worse on five of the six test sets.
- **Splitting or joining notes with rules:** every fix created new mistakes.
- **Correcting the pitch with a pitch tracker:** it made flamenco a lot worse.
- **Computing only the singing part of the output:** 1.3 to 1.5 times faster on a CPU, but no gain on a GPU.

## 4. How it works

```
   recordings + labels                         YourMT3+ (original model)
   (6 datasets)                                          │
           │                                             │
           ▼                                             │
   one note format, split into                           │
   training / validation / test                          │
           │                                             │
           ├── training songs ──► fine-tuning ◄──────────┤
           │                           │                 │
           │                           ▼                 ▼
           │                      our models      original model
           │                           │                 │
           │                           ▼                 ▼
           └── test songs ──────► transcribe ──► notes (MIDI)
                                                         │
                         two passes joined (our models)  │
                                                         ▼
                                       compare with the labels: scores,
                                       error types, corrections per minute
```

- We train on 203 recordings from CSD and N20EMv2. Every 2,000 steps we test on 16 other songs and keep the best
  version. The test sets are never used to choose a model.
- For the overlapping pieces, the second pass moves all cuts by one second. For each note, we keep the version where its
  start is far from a cut.

## 5. Repository structure

```
GEN_AI_project/
├── scripts/                        # The whole pipeline, numbered in order
│   ├── 00_common.py                # Paths and small functions used everywhere
│   ├── 01_setup_yourmt3.py         # Downloads the original model
│   ├── 02_download_data.py         # Downloads the datasets
│   ├── 03_make_splits.py           # Chooses training, validation and test songs
│   ├── 04_prepare_labels.py        # Puts all labels in one note format
│   ├── 05_transcribe.py            # Audio in, MIDI out
│   ├── 06_score.py                 # Compares the MIDI with the labels
│   ├── 07_prepare_training_data.py # Converts the data for training
│   ├── 08_train.py                 # Fine-tunes the model
│   ├── 09_unmerged_lora.py         # Speed test for LoRA
│   ├── 10_basic_pitch.py           # Runs Basic Pitch, to compare
│   ├── 11_statistics.py            # Confidence intervals and significance tests
│   ├── 12_postprocess.py           # The correction rules that didn't help
│   ├── 13_overlap.py               # Joins the two passes
│   └── tests/                      # Automatic tests
├── tools/                          # Extra analyses: errors, cuts, Korean, speed
├── notebooks/                      # Figures with comments, from first test to final results
├── outputs/                        # Notes, scores, figures and write-ups of every model
├── docs/                           # Our proposal and the course guidelines
├── data/                           # Recordings and labels (not on GitHub, made by 02-04)
├── yourmt3/                        # Original and trained models (not on GitHub, made by 01 and 08)
└── requirements-lock.txt           # Exact package versions
```

Where to find the details:

| Topic | File |
|---|---|
| Main results, with all figures | [05_final_results.ipynb](GEN_AI_project/notebooks/05_final_results.ipynb) |
| Speed study and benchmark | [06_improvements.ipynb](GEN_AI_project/notebooks/06_improvements.ipynb) |
| Training | [fine_tuning_results.md](GEN_AI_project/outputs/fine_tuning/fine_tuning_results.md) |
| Overlapping pieces | [overlap.md](GEN_AI_project/outputs/error_analysis/overlap.md) |
| Why Korean got worse | [korean_forgetting.md](GEN_AI_project/outputs/error_analysis/korean_forgetting.md) |
| Sound examples | [audio_examples](GEN_AI_project/outputs/audio_examples/README.md) |

YourMT3+ gives us the model and its training code. Everything in `scripts/`, `tools/` and `notebooks/` is our own work.

## 6. Installation

You need Python 3.11, Git with git-lfs, ffmpeg and an NVIDIA GPU (12 GB of memory to train the whole model).

```bash
git clone https://github.com/Erulan123/GEN_AI_project.git
cd GEN_AI_project

py -3.11 -m venv .venv
source .venv/Scripts/activate       # Windows, in Git Bash
# python3.11 -m venv .venv && source .venv/bin/activate      # Linux

python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt               # on Linux: requirements.txt
```

To check the installation (about 15 seconds):

```bash
python -m pytest -m "not slow and not gpu and not data"
```

## 7. Running the pipeline

Run everything from the repository root, with the virtual environment active.

**Get the model and the data** (about 14 GB):

```bash
python scripts/01_setup_yourmt3.py
python scripts/02_download_data.py
python scripts/03_make_splits.py
python scripts/04_prepare_labels.py
```

Two datasets need permission from their authors. The others download by themselves.

- **TONAS:** put the `TONAS` folder in `data/raw/tonas/`.
- **Opencpop:** put `opencpop_segments.zip` in `data/raw/opencpop/`, then run
  `OPENCPOP_PASSWORD=<password> python scripts/02_download_data.py --dataset opencpop` with the password from your
  access email.

If you don't have them, leave `tonas_test` and `opencpop_test` out of the list below, and give script 13 your test sets
with `--test-sets`.

**Test the original model:**

```bash
TESTS="n20emv2_test csd_test2 csd_test3 tonas_test opencpop_test ismir2014_test"

for t in $TESTS; do
  python scripts/05_transcribe.py --test-set $t
  python scripts/06_score.py --test-set $t
done
```

**Train:**

```bash
python scripts/07_prepare_training_data.py
python scripts/08_train.py --variant full      # or lora4, lora16, decoder, decoder_gauss
```

**Transcribe twice, join and score:**

```bash
for t in $TESTS; do
  python scripts/05_transcribe.py --test-set $t --checkpoint g8_full@best.ckpt --run-name full
  python scripts/05_transcribe.py --test-set $t --checkpoint g8_full@best.ckpt --run-name full_shift --shift 1.024
done

python scripts/13_overlap.py

for t in $TESTS; do
  python scripts/06_score.py --test-set $t --run full              # one pass
  python scripts/06_score.py --test-set $t --run full_overlap      # two passes joined
done
```

**Fast setting:** add these options to script 05:

```bash
--precision bf16 --batch-size 64 --singing-only --constrain --skip-silence 40
```

The scores are saved in `outputs/<model>/<test set>/scores.csv`.

## 8. Reproducibility

- **Scoring our saved notes** gives exactly our scores.
- **Training again** can give slightly different scores.
- **Time:** training our five models took 5.7 hours on an RTX 5080. All the runs of the project together took about 15
  hours.

## 9. Known limitations

- **Flamenco is still hard.** The model writes many fast, short notes as one long note.
- **It got slightly worse at Korean.** We trained on English only, and the model now starts Korean notes about 10 ms too
  early. Training only the decoder avoids this (0.830, against 0.826 for the original).
- **Some "mistakes" are not the model's fault.** In about half of the wrong pitches, the singer was off the written note
  and the model wrote what they really sang.
- **We trained each model only once**, so small differences between them can be luck.
- **We didn't test with real users.** The corrections per minute are counted from the errors.
- **It isn't made for live use.** The second pass needs to hear what comes after a cut.

## 10. Credits and licences

- **Model:** YourMT3+, by Chang, Benetos, Kirchhoff and Dixon (2024), Apache-2.0.
- **Other tools:** [Basic Pitch](https://github.com/spotify/basic-pitch) to compare, and
  [mir_eval](https://github.com/craffel/mir_eval) to score.
- **Our code:** MIT, see [LICENSE](GEN_AI_project/LICENSE). To cite it, see [CITATION.cff](GEN_AI_project/CITATION.cff).
- **Use of AI:** the code was written with help from Claude Code (Anthropic). The git history shows who changed what.

The recordings are not in this repository, because several licences don't allow sharing them:

| Dataset | Used for | Licence |
|---|---|---|
| [CSD](https://zenodo.org/record/4916302) (Choi et al. 2020) | training and testing | CC BY-NC-SA 4.0 |
| [N20EMv2](https://zenodo.org/records/10814703) (Gu et al. 2024) | training and testing | CC BY-SA 4.0 |
| ISMIR2014 (Molina et al. 2014) | testing | CC BY-NC-ND 4.0 |
| TONAS (Mora et al. 2010) | testing | non-commercial research |
| Opencpop (Wang et al. 2022) | testing | non-commercial, on request |
