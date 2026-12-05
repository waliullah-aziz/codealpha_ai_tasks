"""
Language Translation Tool
=========================
CodeAlpha Artificial Intelligence Internship - Task 1
Author: Waliullah Aziz (Student ID: CA/DF1/433163)

What this program does
----------------------
It translates text from one language to another using the free
`deep-translator` library (which talks to Google Translate).

Features:
  * Translate any text to a target language, e.g. English -> Pashto.
  * Auto-detect the source language (Google does this when source="auto").
  * A small built-in language guesser for English, Pashto, Persian/Dari,
    Urdu and Arabic (handy for showing the detected language).
  * `--list` prints the friendly language list.
  * `--demo` runs a small demonstration.
  * If there is no internet (or Google is rate-limiting us), the program
    prints a friendly error message instead of crashing, and the demo
    falls back to a tiny built-in offline dictionary so you can still
    see how the tool works.

How to run
----------
    python translator.py "Hello, how are you?" --to ps
    python translator.py "سلام، څنګه یې؟"            (auto-detect -> English)
    python translator.py --list
    python translator.py --demo
"""

import argparse
import sys

# deep-translator is the only external library we need here.
# GoogleTranslator sends the text to Google Translate and returns the result.
from deep_translator import GoogleTranslator
from deep_translator.exceptions import (
    LanguageNotSupportedException,
    NotValidPayload,
    RequestError,
    TooManyRequests,
    TranslationNotFound,
)

# ---------------------------------------------------------------------------
# Language table
# ---------------------------------------------------------------------------
# Keys are the language codes Google Translate understands.
# We keep a short, friendly list. Google supports 130+ languages in total;
# these are the ones most useful for this project.
LANGUAGES = {
    "en": "English",
    "ps": "Pashto",
    "fa": "Persian (Dari)",
    "ur": "Urdu",
    "ar": "Arabic",
    "hi": "Hindi",
    "tr": "Turkish",
    "ru": "Russian",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "zh-CN": "Chinese (Simplified)",
}

# ---------------------------------------------------------------------------
# A tiny offline dictionary (demo / no-internet fallback)
# ---------------------------------------------------------------------------
# This is NOT real machine translation. It only knows a few common phrases.
# It exists so the demo can still run on a machine with no internet, and it
# is always clearly labelled "offline demo" when it is used.
OFFLINE_PHRASES = {
    # (source_text_lowercase, target_code) -> translation
    ("hello", "ps"): "سلام",
    ("hello", "fa"): "سلام",
    ("hello", "ur"): "ہیلو",
    ("hello", "ar"): "مرحبا",
    ("thank you", "ps"): "مننه",
    ("thank you", "fa"): "تشکر",
    ("thank you", "ur"): "شکریہ",
    ("thank you", "ar"): "شكرا لك",
    ("good morning", "ps"): "سهار مو په خير",
    ("good morning", "fa"): "صبح بخیر",
    ("good morning", "ur"): "صبح بخیر",
    ("good morning", "ar"): "صباح الخير",
    ("how are you?", "ps"): "څنګه یې؟",
    ("how are you?", "fa"): "حال شما چطور است؟",
    ("how are you?", "ur"): "آپ کیسے ہیں؟",
    ("how are you?", "ar"): "كيف حالك؟",
    ("سلام", "en"): "Hello (peace)",
    ("مننه", "en"): "Thank you",
    ("شکریہ", "en"): "Thank you",
    ("شكرا لك", "en"): "Thank you",
}


# ---------------------------------------------------------------------------
# Simple language guesser
# ---------------------------------------------------------------------------
# Google Translate detects the language itself when we use source="auto",
# but it does not tell us WHICH language it found. This small function makes
# an educated guess for the five languages this project cares about, using
# two clues:
#   1. The writing system (Latin letters vs Arabic script).
#   2. Special letters that only one of the languages uses
#      (for example Pashto has ټ ډ ړ ږ ښ, Urdu has ے and ھ).
def detect_language(text: str) -> str:
    """Guess the language of `text`. Returns a language code like 'en'."""
    # Clue set: letters unique (or almost unique) to one language.
    pashto_letters = set("ټډړږښڅګڼېۍ")
    urdu_letters = set("ےھٹڈڑ")
    persian_letters = set("پچگژ")

    has_arabic_script = any("\u0600" <= ch <= "\u06ff" for ch in text)
    has_latin_script = any("a" <= ch.lower() <= "z" for ch in text)

    if has_arabic_script:
        if any(ch in pashto_letters for ch in text):
            return "ps"
        if any(ch in urdu_letters for ch in text):
            return "ur"
        if any(ch in persian_letters for ch in text):
            return "fa"
        # Plain Arabic script with no special letters: most likely Arabic,
        # but it could also be Persian/Dari or Pashto written simply.
        return "ar"
    if has_latin_script:
        return "en"
    return "unknown"


# ---------------------------------------------------------------------------
# Core translation functions
# ---------------------------------------------------------------------------
def translate_online(text: str, source: str, target: str) -> str:
    """Translate using Google Translate (needs internet)."""
    translator = GoogleTranslator(source=source, target=target)
    return translator.translate(text)


def translate_offline(text: str, target: str):
    """Look the text up in the tiny built-in dictionary.

    Returns the translation, or None if the phrase is not in the dictionary.
    """
    return OFFLINE_PHRASES.get((text.strip().lower(), target))


def friendly_error(exc: Exception) -> str:
    """Turn library exceptions into a calm, human message."""
    if isinstance(exc, TooManyRequests):
        return (
            "Google Translate is rate-limiting this network right now "
            "(too many requests). Please wait a little and try again."
        )
    if isinstance(exc, LanguageNotSupportedException):
        return (
            "That language code is not supported. "
            "Run with --list to see the friendly language list."
        )
    if isinstance(exc, (RequestError, ConnectionError, TimeoutError)):
        return (
            "Could not reach Google Translate. Please check your internet "
            "connection and try again."
        )
    if isinstance(exc, (NotValidPayload, TranslationNotFound)):
        return "The text could not be translated (empty or unsupported text)."
    return f"Translation failed: {exc}"


def do_translate(text: str, source: str, target: str) -> int:
    """Translate one piece of text and print the result. Returns exit code."""
    detected = detect_language(text)
    detected_name = LANGUAGES.get(detected, "unknown")
    shown_source = source if source != "auto" else f"auto (looks like {detected_name})"

    print(f"Original ({shown_source}): {text}")
    try:
        result = translate_online(text, source, target)
    except Exception as exc:  # noqa: BLE001 - we want one friendly handler
        print(f"[!] {friendly_error(exc)}")
        # Offer the offline dictionary as a last resort for known phrases.
        offline = translate_offline(text, target)
        if offline is not None:
            print(f"[offline dictionary] {LANGUAGES.get(target, target)}: {offline}")
        return 1

    print(f"Translated ({LANGUAGES.get(target, target)}): {result}")
    return 0


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def run_demo() -> int:
    """Run a small demonstration of the tool.

    Tries the live online translation first. If the network is unavailable
    or rate-limited, it honestly says so and shows the offline dictionary
    demo instead - it never pretends an offline result came from Google.
    """
    print("=" * 64)
    print("LANGUAGE TRANSLATION TOOL - DEMO")
    print("=" * 64)

    samples = [
        ("How are you?", "ps"),
        ("Thank you", "fa"),
        ("Good morning", "ur"),
        ("Hello", "ar"),
    ]

    # First, test whether the live service answers at all.
    print("\nStep 1: checking the live Google Translate service...")
    live_ok = True
    try:
        translate_online("Hello", "en", "es")
        print("Live service: OK")
    except Exception as exc:  # noqa: BLE001
        live_ok = False
        print(f"Live service: NOT available here. {friendly_error(exc)}")

    print("\nStep 2: sample translations")
    for text, target in samples:
        print("-" * 64)
        if live_ok:
            do_translate(text, "auto", target)
        else:
            offline = translate_offline(text, target)
            if offline is not None:
                print(f"Original (English): {text}")
                print(
                    f"[offline dictionary demo] "
                    f"{LANGUAGES.get(target, target)}: {offline}"
                )
            else:
                print(f"Original (English): {text}")
                print("[offline dictionary demo] phrase not in the tiny dictionary")

    print("-" * 64)
    if not live_ok:
        print(
            "NOTE: The results above came from the tiny built-in offline\n"
            "dictionary, NOT from Google Translate, because the live service\n"
            "could not be used from this network. On a normal internet\n"
            "connection the same commands give real Google translations."
        )
    return 0


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Translate text between languages (powered by Google Translate)."
    )
    parser.add_argument("text", nargs="?", help="The text to translate.")
    parser.add_argument(
        "--to",
        dest="target",
        default="en",
        help="Target language code, e.g. ps, fa, ur, ar, en (default: en).",
    )
    parser.add_argument(
        "--from",
        dest="source",
        default="auto",
        help="Source language code (default: auto = detect automatically).",
    )
    parser.add_argument(
        "--list", action="store_true", help="Show the friendly language list and exit."
    )
    parser.add_argument(
        "--demo", action="store_true", help="Run the built-in demonstration and exit."
    )
    args = parser.parse_args(argv)

    if args.list:
        print("Supported languages (friendly list):")
        for code, name in LANGUAGES.items():
            print(f"  {code:>6}  -  {name}")
        print("\nGoogle Translate supports 130+ languages; any valid code works.")
        return 0

    if args.demo:
        return run_demo()

    if not args.text:
        parser.print_help()
        print("\nTip: try  python translator.py \"Hello\" --to ps")
        return 2

    if args.target not in LANGUAGES:
        # Not in our friendly list - it may still be a valid Google code,
        # so we warn but let the library be the judge.
        print(f"Note: '{args.target}' is not in the friendly list (see --list). Trying anyway...")

    return do_translate(args.text, args.source, args.target)


if __name__ == "__main__":
    sys.exit(main())
