"""
Music Generation with AI (LSTM Neural Network)
==============================================
CodeAlpha Artificial Intelligence Internship - Task 3
Author: Waliullah Aziz (Student ID: CA/DF1/433163)

What this program does
----------------------
It trains a real LSTM (Long Short-Term Memory) neural network on a small
set of well-known public-domain melodies, then asks the trained network
to compose a NEW melody, note by note, and saves it as a MIDI file
(`generated_melody.mid`) that any music player can play.

How it works, step by step
--------------------------
1. TRAINING DATA: several famous melodies (Ode to Joy, Twinkle Twinkle,
   Frere Jacques, ...) are written out below as lists of MIDI note
   numbers. MIDI numbers are just a standard way to name piano keys:
   60 = middle C, 62 = D, 64 = E, and so on.
2. EXAMPLES: from each melody we cut many short windows, e.g. 8 notes.
   The task for the network: "given these 8 notes, guess note number 9".
3. THE NETWORK: an Embedding layer turns each note into a small vector,
   an LSTM layer reads the sequence and remembers the musical pattern,
   and a Linear layer outputs a score for every possible next note.
4. TRAINING: the network guesses, we compare with the true next note
   (cross-entropy loss), and PyTorch adjusts the weights (backpropagation
   through time). The loss printed during training goes DOWN, which is
   how we know the network is learning.
5. GENERATION: we give the trained network a few starting notes and let
   it pick the next note again and again (sampling with "temperature",
   so it is creative but not random). The result is saved as MIDI.

How to run
----------
    python music_generator.py                  -> train + generate
    python music_generator.py --epochs 500     -> train longer
    python music_generator.py --length 48      -> generate 48 notes
    python music_generator.py --play-info      -> describe the saved MIDI
"""

import argparse
import random
import sys

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Step 1: training data - public-domain melodies as MIDI note numbers
# ---------------------------------------------------------------------------
# Note numbers: C4 (middle C) = 60, D4 = 62, E4 = 64, F4 = 65, G4 = 67,
# A4 = 69, B4 = 71, C5 = 72. Each number here is one quarter note.
MELODIES = {
    "Ode to Joy (Beethoven, 1824)": [
        64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 64, 62, 62,
        64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 62, 60, 60,
    ],
    "Twinkle Twinkle Little Star (traditional)": [
        60, 60, 67, 67, 69, 69, 67, 67, 65, 65, 64, 64, 62, 62, 60, 60,
        67, 67, 65, 65, 64, 64, 62, 62, 67, 67, 65, 65, 64, 64, 62, 62,
    ],
    "Frere Jacques (traditional)": [
        60, 62, 64, 60, 60, 62, 64, 60, 64, 65, 67, 67,
        64, 65, 67, 67, 60, 62, 64, 60, 60, 62, 64, 60,
    ],
    "Mary Had a Little Lamb (traditional)": [
        64, 62, 60, 62, 64, 64, 64, 64, 62, 62, 62, 62,
        64, 67, 67, 67, 64, 62, 60, 62, 64, 64, 64, 64,
        62, 62, 64, 62, 60, 60,
    ],
    "Au Clair de la Lune (traditional)": [
        60, 60, 60, 62, 64, 64, 62, 62, 60, 64, 62, 62, 60, 60,
        60, 60, 60, 62, 64, 64, 62, 62, 60, 64, 62, 62, 60, 60,
    ],
    "Jingle Bells chorus (Pierpont, 1857)": [
        64, 64, 64, 64, 64, 64, 64, 64, 67, 67, 60, 60, 62, 62, 64, 64,
        65, 65, 65, 65, 65, 64, 64, 64, 64, 62, 62, 64, 62, 62, 67, 67,
    ],
    "Lightly Row (traditional)": [
        60, 64, 67, 67, 64, 65, 64, 62, 60, 62, 64, 64,
        60, 64, 67, 67, 64, 65, 64, 62, 60, 62, 64, 62, 60, 60,
    ],
}

SEQUENCE_LENGTH = 8  # the network looks at 8 notes to predict the 9th


def build_dataset():
    """Turn the melodies into (input_sequence, next_note) training pairs.

    Returns the pairs as tensors plus the note<->index mappings. The LSTM
    works with small index numbers (0, 1, 2, ...), so every MIDI note is
    mapped to an index and back.
    """
    all_notes = sorted({note for melody in MELODIES.values() for note in melody})
    note_to_index = {note: i for i, note in enumerate(all_notes)}
    index_to_note = {i: note for note, i in note_to_index.items()}

    inputs, targets = [], []
    for melody in MELODIES.values():
        coded = [note_to_index[n] for n in melody]
        # Slide a window over the melody: 8 notes in, the next note is the
        # correct answer the network must learn to predict.
        for start in range(len(coded) - SEQUENCE_LENGTH):
            inputs.append(coded[start : start + SEQUENCE_LENGTH])
            targets.append(coded[start + SEQUENCE_LENGTH])

    x = torch.tensor(inputs, dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.long)
    return x, y, note_to_index, index_to_note


# ---------------------------------------------------------------------------
# Step 2: the LSTM model
# ---------------------------------------------------------------------------
class MelodyLSTM(nn.Module):
    """A small LSTM that predicts the next note of a melody."""

    def __init__(self, vocab_size, embed_size=32, hidden_size=128, num_layers=2):
        super().__init__()
        # Embedding: turns a note index into a small list of numbers the
        # network can work with (it learns what each note "means").
        self.embedding = nn.Embedding(vocab_size, embed_size)
        # LSTM: reads the note sequence one step at a time and keeps a
        # memory of what came before - this is what lets it learn musical
        # patterns instead of single notes.
        self.lstm = nn.LSTM(
            embed_size, hidden_size, num_layers, batch_first=True
        )
        # Linear (output) layer: scores every possible next note.
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)          # (batch, seq, embed)
        lstm_out, _hidden = self.lstm(embedded)  # (batch, seq, hidden)
        last_step = lstm_out[:, -1, :]        # we only need the last step
        return self.output(last_step)         # (batch, vocab)


# ---------------------------------------------------------------------------
# Step 3: training
# ---------------------------------------------------------------------------
def train_model(model, x, y, epochs):
    """Train the LSTM and print the loss as it goes down."""
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    print(f"Training on {len(x)} examples for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        predictions = model(x)
        loss = loss_function(predictions, y)
        loss.backward()       # backpropagation through time
        optimizer.step()      # adjust the weights a little
        if epoch == 1 or epoch % 50 == 0:
            # Accuracy: how often the network's best guess is correct.
            with torch.no_grad():
                accuracy = (predictions.argmax(dim=1) == y).float().mean().item()
            print(f"  epoch {epoch:>4}  loss = {loss.item():.4f}  accuracy = {accuracy:.0%}")
    return model


# ---------------------------------------------------------------------------
# Step 4: generation (composing a new melody)
# ---------------------------------------------------------------------------
def generate_melody(model, seed_notes, note_to_index, index_to_note,
                    length=32, temperature=0.9):
    """Let the trained LSTM compose: predict one note, add it, repeat."""
    model.eval()
    sequence = [note_to_index[n] for n in seed_notes]
    generated = list(seed_notes)

    with torch.no_grad():
        for _ in range(length - len(seed_notes)):
            window = torch.tensor([sequence[-SEQUENCE_LENGTH:]], dtype=torch.long)
            scores = model(window)[0]
            # Temperature controls creativity: we turn the scores into
            # probabilities and SAMPLE a note instead of always taking the
            # single best guess (which would loop the same notes forever).
            probabilities = torch.softmax(scores / temperature, dim=0)
            next_index = torch.multinomial(probabilities, 1).item()
            sequence.append(next_index)
            generated.append(index_to_note[next_index])
    return generated


# ---------------------------------------------------------------------------
# Step 5: save the melody as a MIDI file (using the tiny `mido` library)
# ---------------------------------------------------------------------------
def save_midi(notes, path, tempo_bpm=112):
    """Write the notes to a standard MIDI file, one quarter note each."""
    import mido

    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm)))
    track.append(mido.Message("program_change", program=0, time=0))  # piano
    for note in notes:
        track.append(mido.Message("note_on", note=note, velocity=80, time=0))
        track.append(mido.Message("note_off", note=note, velocity=0, time=480))
    mid.save(path)
    return path


def describe_midi(path):
    """Read a MIDI file back and describe it (used by --play-info)."""
    import mido

    mid = mido.MidiFile(path)
    notes = [
        msg.note
        for track in mid.tracks
        for msg in track
        if msg.type == "note_on" and msg.velocity > 0
    ]
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    readable = [f"{names[n % 12]}{n // 12 - 1}" for n in notes]
    print(f"MIDI file: {path}")
    print(f"Length: {mid.length:.1f} seconds, {len(notes)} notes")
    print("Notes:", " ".join(readable))
    return notes


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi_number):
    return f"{NOTE_NAMES[midi_number % 12]}{midi_number // 12 - 1}"


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Train an LSTM on classic melodies and generate a new one."
    )
    parser.add_argument("--epochs", type=int, default=300,
                        help="Training epochs (default: 300).")
    parser.add_argument("--length", type=int, default=32,
                        help="Notes in the generated melody (default: 32).")
    parser.add_argument("--temperature", type=float, default=0.9,
                        help="Sampling creativity, 0.5-1.2 is a good range.")
    parser.add_argument("--output", default="generated_melody.mid",
                        help="Where to save the MIDI file.")
    parser.add_argument("--play-info", action="store_true",
                        help="Only describe the existing generated_melody.mid.")
    args = parser.parse_args(argv)

    if args.play_info:
        describe_midi(args.output)
        return 0

    # Fixed seeds: the same run gives the same result every time, which
    # makes the project easy to test and demonstrate.
    torch.manual_seed(42)
    random.seed(42)

    print("=" * 64)
    print("MUSIC GENERATION WITH AI - LSTM NEURAL NETWORK")
    print("=" * 64)
    print(f"Training melodies: {len(MELODIES)}")
    for name in MELODIES:
        print(f"  - {name}")

    x, y, note_to_index, index_to_note = build_dataset()
    print(f"Vocabulary: {len(note_to_index)} different notes "
          f"({note_name(min(note_to_index))} to {note_name(max(note_to_index))})")

    model = MelodyLSTM(vocab_size=len(note_to_index))
    print(f"Model: Embedding + LSTM (hidden 128, 2 layers) + Linear, "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")

    train_model(model, x, y, epochs=args.epochs)

    # Start the new melody with a neutral arpeggio seed (C-E-G-E...) that
    # is NOT the opening of any training melody. This matters: if we seed
    # with a famous opening, the network simply recites that melody from
    # memory. A neutral seed forces it to compose its own continuation,
    # so the result is a new melody in the style of the training data.
    torch.manual_seed(7)  # fixed generation seed = reproducible output
    seed = [60, 64, 67, 64, 60, 64, 67, 69]
    melody = generate_melody(
        model, seed, note_to_index, index_to_note,
        length=args.length, temperature=args.temperature,
    )

    print("\nGenerated melody (note names):")
    print("  " + " ".join(note_name(n) for n in melody))
    save_midi(melody, args.output)
    print(f"\nSaved: {args.output}  (play it with any music player / VLC)")
    describe_midi(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
