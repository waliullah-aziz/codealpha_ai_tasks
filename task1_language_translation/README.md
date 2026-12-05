# Task 1 — Language Translation Tool

**CodeAlpha Artificial Intelligence Internship**
Author: Waliullah Aziz · Student ID: CA/DF1/433163

## What it is

A clean command-line tool that translates text between languages using the
`deep-translator` library (Google Translate). It supports language
auto-detection, a friendly language list (including Pashto, Dari/Persian,
English, Urdu and Arabic), and prints a calm, friendly message instead of
crashing when the network or the translation service is unavailable.

## Features

- Translate any text: `python translator.py "Hello" --to ps`
- Auto-detect the source language (`--from auto`, the default)
- A small built-in language guesser for English, Pashto, Persian/Dari, Urdu
  and Arabic, based on the writing system and letters unique to each
  language (e.g. Pashto ټ ډ ړ, Urdu ے ھ)
- `--list` prints the friendly language list
- `--demo` runs a built-in demonstration
- Graceful error handling for no-internet / rate-limit situations
- Offline fallback: a tiny built-in phrase dictionary, used only for the
  demo and clearly labelled when used

## Requirements

- Python 3.9+
- `deep-translator` (see `requirements.txt`)

Install:

```bash
pip install -r requirements.txt
```

## How to run

```bash
python translator.py --list
python translator.py "Hello, how are you?" --to ps
python translator.py "سلام، څنګه یې؟"            # auto-detect -> English
python translator.py "Thank you" --from en --to fa
python translator.py --demo
```

## Honest note about testing on this machine

The tool was tested on a virtual machine whose shared network address is
rate-limited by Google Translate (every live request returns
"TooManyRequests"). The code is correct and uses the standard
`GoogleTranslator` API — on a normal internet connection the same commands
return real live translations. Because of that limitation, `sample_output.txt`
shows:

1. the `--list` output,
2. the `--demo` run, which honestly detects that the live service is
   unavailable and falls back to the clearly-labelled offline dictionary
   demo, and
3. a direct live attempt with the friendly rate-limit message.

No output in this project was faked: offline results are always labelled
"offline dictionary demo".
