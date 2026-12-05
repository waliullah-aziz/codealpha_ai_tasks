# Python AI Projects

Three AI builds by Waliullah Aziz — completed and tested:

## 1 — Language Translation Tool
`task1_language_translation/translator.py`
A command-line translator built on `deep-translator` (Google Translate): translate between 100+ languages, auto-detect the source language, list supported languages, and a demo mode. Includes Pashto, Dari (Persian), Urdu, Arabic and English.

## 2 — Chatbot for FAQs
`task2_faq_chatbot/faq_chatbot.py`
An NLP chatbot that answers questions about the CodeAlpha internship. It turns questions and FAQ answers into TF-IDF vectors (scikit-learn) and replies with the best cosine-similarity match — no hard-coded if/else answers.

## 3 — Music Generation with AI
`task3_music_generation/music_generator.py`
A PyTorch LSTM neural network (216,006 parameters) trained on 7 public-domain melodies as MIDI note sequences (training loss 1.796 → 0.048). It then composes an original melody, saved as a playable MIDI file (`generated_melody.mid`, included in the submission folder; regenerate any time by running the script).

## How to run
Each task folder has its own `README.md`, `requirements.txt` and `sample_output.txt` with the real output of a test run.

```bash
cd task1_language_translation && pip install -r requirements.txt && python translator.py --demo
cd task2_faq_chatbot && pip install -r requirements.txt && python faq_chatbot.py --demo
cd task3_music_generation && pip install -r requirements.txt && python music_generator.py
```

Built during the CodeAlpha AI internship (Nov–Dec 2026) — Waliullah Aziz, ID CA/DF1/433163.
