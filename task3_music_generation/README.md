# Task 3 — Music Generation with AI

**CodeAlpha Artificial Intelligence Internship**
Author: Waliullah Aziz · Student ID: CA/DF1/433163

## What it is

A program that trains a real **LSTM neural network** (PyTorch) on seven
well-known public-domain melodies and then lets the trained network
**compose a new melody**, which is saved as a playable MIDI file
(`generated_melody.mid`).

## How it works

1. **Training data** — Ode to Joy, Twinkle Twinkle Little Star, Frère
   Jacques, Mary Had a Little Lamb, Au Clair de la Lune, Jingle Bells and
   Lightly Row, written out in the code as MIDI note numbers
   (60 = middle C, 64 = E, 67 = G, ...).
2. **Examples** — sliding windows of 8 notes; the network must predict
   the 9th note (146 training examples).
3. **Model** — Embedding → LSTM (hidden size 128, 2 layers) → Linear,
   216,006 parameters.
4. **Training** — cross-entropy loss + Adam optimizer. In the captured
   run the loss fell from **1.796 → 0.048** and next-note accuracy rose
   from **23% → 97%** over 300 epochs (~20 seconds on CPU).
5. **Generation** — starting from a neutral arpeggio seed (deliberately
   *not* a famous opening, so the network composes instead of reciting),
   the network samples one note at a time with temperature 0.9.
6. **Output** — the 32-note melody is written to `generated_melody.mid`
   with the tiny `mido` library (piano, 112 BPM, ≈17 seconds).

## Requirements

- Python 3.9+
- `torch` (CPU) and `mido` (see `requirements.txt`)

Install:

```bash
pip install -r requirements.txt
```

Note: PyTorch is a large download (~200 MB for the CPU wheel). Everything
else in this project is tiny.

## How to run

```bash
python music_generator.py                  # train + generate + save MIDI
python music_generator.py --epochs 500     # train longer
python music_generator.py --length 48      # compose 48 notes
python music_generator.py --play-info      # describe the saved MIDI file
```

Play `generated_melody.mid` with VLC or any MIDI player.

## Honest notes

- The dataset is small (6 different notes, C major), so the compositions
  are simple folk-style tunes — that is expected for a first LSTM project
  and the code explains every step.
- Training and generation use fixed random seeds, so re-running the
  program reproduces the same loss curve and the same melody.
- See `sample_output.txt` for the real captured training run.
