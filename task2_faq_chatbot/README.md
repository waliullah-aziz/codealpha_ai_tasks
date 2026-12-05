# Task 2 — Chatbot for FAQs

**CodeAlpha Artificial Intelligence Internship**
Author: Waliullah Aziz · Student ID: CA/DF1/433163

## What it is

A chatbot that answers frequently asked questions about the CodeAlpha
internship (duration, tasks, certificate, submission, deadlines, and more).

It does **not** use hand-written if/else rules. It uses a classic NLP
technique:

1. **TF-IDF** turns every known FAQ question into a vector of numbers.
   Rare, meaningful words (like "certificate") get high weights; common
   words get low weights.
2. Your question is converted with the same TF-IDF model.
3. **Cosine similarity** finds the known question closest to yours, and
   the bot replies with that FAQ's answer.
4. If the best similarity is below a threshold (0.20), the bot honestly
   says it does not know instead of guessing.

The tokenizer and stopword list are written by hand inside
`faq_chatbot.py` — no NLTK needed — so every step of the text cleaning is
visible.

## Requirements

- Python 3.9+
- `scikit-learn` (see `requirements.txt`)

Install:

```bash
pip install -r requirements.txt
```

## How to run

```bash
python faq_chatbot.py           # interactive chat, type 'quit' to exit
python faq_chatbot.py --demo    # scripted demo questions
```

## Example questions it answers

- "How long is the internship?"
- "Do I have to complete all 4 tasks?"
- "Will I get a certificate?"
- "How do I submit my work?"
- "What is the last date to submit?"
- "Is the internship remote?"

See `sample_output.txt` for a real captured run of the demo mode plus an
interactive session, including an off-topic question ("What is the weather
like today?") that correctly receives the fallback answer.
