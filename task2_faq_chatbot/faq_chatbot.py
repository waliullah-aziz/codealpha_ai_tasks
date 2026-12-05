"""
Chatbot for FAQs (TF-IDF + Cosine Similarity)
=============================================
CodeAlpha Artificial Intelligence Internship - Task 2
Author: Waliullah Aziz (Student ID: CA/DF1/433163)

What this program does
----------------------
A small rule-free chatbot: it does NOT use if/else rules to answer.
Instead it uses a classic AI / NLP technique:

  1. Every known FAQ question is turned into numbers with TF-IDF
     (Term Frequency - Inverse Document Frequency). Words that appear
     in many questions (like "the") get a low weight; rare, meaningful
     words (like "certificate") get a high weight.
  2. When you ask a question, it is turned into numbers the same way.
  3. Cosine similarity measures the angle between your question's
     number-vector and every FAQ question's vector. The closest match
     wins, and the bot replies with that FAQ's answer.

The tokenizer and the stopword list are written by hand in this file
(no NLTK needed), so you can see exactly how the text is cleaned.

How to run
----------
    python faq_chatbot.py            -> interactive chat
    python faq_chatbot.py --demo     -> scripted demo questions
"""

import argparse
import re
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Step 1: text cleaning (our own tiny tokenizer + stopword list)
# ---------------------------------------------------------------------------
# Stopwords are very common words that carry little meaning for matching,
# e.g. "what", "is", "the". Removing them helps TF-IDF focus on the
# important words like "certificate" or "deadline".
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been",
    "what", "when", "where", "who", "how", "why", "which",
    "do", "does", "did", "can", "could", "will", "would", "should",
    "i", "me", "my", "you", "your", "we", "our", "it", "its", "this", "that",
    "of", "to", "in", "on", "for", "and", "or", "at", "by", "with", "about",
    "please", "tell", "give", "get", "got",
}

# A token is a sequence of letters/digits (we also keep apostrophes inside
# words, e.g. "don't"). Everything else (punctuation) is discarded.
TOKEN_PATTERN = re.compile(r"[a-z0-9']+")


def tokenize(text: str):
    """Split text into clean, lowercase, meaningful words."""
    words = TOKEN_PATTERN.findall(text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


# ---------------------------------------------------------------------------
# Step 2: the knowledge base - FAQs about the CodeAlpha internship
# ---------------------------------------------------------------------------
# Each entry has several example phrasings of the same question (more
# phrasings = better matching) and one answer.
FAQ_DATA = [
    {
        "questions": [
            "How long is the internship?",
            "What is the duration of the CodeAlpha internship?",
            "How many months does the internship last?",
            "When does the internship start and end?",
        ],
        "answer": (
            "The CodeAlpha internship runs for about one month. For example, "
            "my Python Programming batch ran from 10 November 2026 to "
            "10 December 2026."
        ),
    },
    {
        "questions": [
            "What tasks do I have to do?",
            "Which projects are in the internship?",
            "Tell me the internship tasks",
            "What are the AI internship tasks?",
        ],
        "answer": (
            "Each domain has its own task list. The Artificial Intelligence "
            "internship has 4 tasks: (1) Language Translation Tool, "
            "(2) Chatbot for FAQs, (3) Object Detection and Tracking, and "
            "(4) Music Generation with AI. The Python internship tasks were "
            "a Hangman game, a Basic Chatbot, and a Stock Portfolio Tracker."
        ),
    },
    {
        "questions": [
            "How many tasks must I complete?",
            "Do I need to complete all the tasks?",
            "How many projects are required for the certificate?",
            "Is completing 2 tasks enough?",
        ],
        "answer": (
            "You do not have to complete every task. For the Artificial "
            "Intelligence internship, completing any 2 or 3 of the 4 tasks "
            "is enough to be eligible for the certificate."
        ),
    },
    {
        "questions": [
            "Will I get a certificate?",
            "Do interns receive a certificate after completion?",
            "How do I get my certificate?",
            "When will I receive the certificate?",
        ],
        "answer": (
            "Yes. Interns who complete the required tasks and submit them "
            "properly receive an internship certificate from CodeAlpha. "
            "Certificates are issued after the internship batch ends - for "
            "my Python batch, CodeAlpha confirmed the certificate would be "
            "issued after the batch end date (10 December 2026)."
        ),
    },
    {
        "questions": [
            "How do I submit my tasks?",
            "Where should I upload my project code?",
            "What is the submission process?",
            "How to submit the completed tasks?",
        ],
        "answer": (
            "The usual process is: (1) put your code in a GitHub repository, "
            "(2) keep the code and a README for each task, and (3) submit "
            "the repository / folder link through the submission route given "
            "by CodeAlpha (submission form or the link they ask you to "
            "share). Always check the instructions in your offer email."
        ),
    },
    {
        "questions": [
            "What is the deadline for submission?",
            "When is the last date to submit tasks?",
            "What is the last date of the internship?",
        ],
        "answer": (
            "Tasks must be submitted before the internship batch ends. For "
            "the current batch the deadline is 10 December 2026."
        ),
    },
    {
        "questions": [
            "Is the internship online or offline?",
            "Is this a remote internship?",
            "Do I need to visit an office?",
            "Can I do the internship from home?",
        ],
        "answer": (
            "The CodeAlpha internship is fully online / remote. You work "
            "from home, build the tasks on your own computer, and submit "
            "them online."
        ),
    },
    {
        "questions": [
            "Who can apply for the internship?",
            "What are the eligibility requirements?",
            "Can a student join this internship?",
            "Do I need a degree to apply?",
        ],
        "answer": (
            "The internship is aimed at students and beginners who want "
            "practical programming experience. You mainly need a computer, "
            "an internet connection, and basic knowledge of your chosen "
            "domain (for example Python for the AI and Python internships)."
        ),
    },
    {
        "questions": [
            "Which programming language is used?",
            "What language are the tasks written in?",
            "Do the AI tasks use Python?",
        ],
        "answer": (
            "The AI and Python internship tasks are built in Python, using "
            "libraries such as deep-translator, scikit-learn and PyTorch / "
            "NumPy depending on the task."
        ),
    },
    {
        "questions": [
            "Hello",
            "Hi there",
            "Hey",
            "Good morning",
        ],
        "answer": (
            "Hello! I am the CodeAlpha FAQ assistant. Ask me about the "
            "internship duration, tasks, certificate, submission process "
            "or deadlines."
        ),
    },
    {
        "questions": [
            "Thank you",
            "Thanks a lot",
            "That was helpful",
        ],
        "answer": "You are welcome! Good luck with your internship tasks.",
    },
]

FALLBACK_ANSWER = (
    "Sorry, I do not have an answer for that yet. I can answer questions "
    "about: internship duration, the tasks, how many tasks to complete, "
    "the certificate, how to submit, deadlines, and whether it is online."
)

# If the best cosine similarity is below this value, the match is too weak
# and we honestly say we do not know, instead of guessing a wrong answer.
SIMILARITY_THRESHOLD = 0.20


# ---------------------------------------------------------------------------
# Step 3: build the TF-IDF model
# ---------------------------------------------------------------------------
class FaqChatbot:
    """A TF-IDF + cosine-similarity FAQ chatbot."""

    def __init__(self, faq_data):
        # Flatten the knowledge base: one row per example question,
        # remembering which answer each question belongs to.
        self.questions = []
        self.answers = []
        for item in faq_data:
            for q in item["questions"]:
                self.questions.append(q)
                self.answers.append(item["answer"])

        # TfidfVectorizer uses OUR tokenizer, so text is cleaned our way.
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=True, token_pattern=None
        )
        # fit_transform learns the vocabulary + IDF weights and converts
        # every FAQ question into a TF-IDF vector (a row of numbers).
        self.question_vectors = self.vectorizer.fit_transform(self.questions)

    def answer(self, user_text: str):
        """Return (answer_text, best_similarity_score)."""
        user_vector = self.vectorizer.transform([user_text])
        scores = cosine_similarity(user_vector, self.question_vectors)[0]
        best_index = int(scores.argmax())
        best_score = float(scores[best_index])
        if best_score < SIMILARITY_THRESHOLD:
            return FALLBACK_ANSWER, best_score
        return self.answers[best_index], best_score


# ---------------------------------------------------------------------------
# Step 4: user interfaces - demo mode and interactive chat
# ---------------------------------------------------------------------------
DEMO_QUESTIONS = [
    "How long is the internship?",
    "What tasks are in the AI internship?",
    "Do I have to complete all 4 tasks?",
    "Will I get a certificate?",
    "How do I submit my work?",
    "What is the last date to submit?",
    "Is the internship remote?",
    "What is the weather like today?",  # off-topic: should get the fallback
]


def run_demo(bot: FaqChatbot) -> None:
    print("=" * 64)
    print("FAQ CHATBOT - DEMO MODE")
    print("=" * 64)
    for q in DEMO_QUESTIONS:
        answer, score = bot.answer(q)
        print(f"\nYou: {q}")
        print(f"Bot (match score {score:.2f}): {answer}")
    print("\n" + "=" * 64)
    print("Demo finished.")


def run_chat(bot: FaqChatbot) -> None:
    print("=" * 64)
    print("CodeAlpha FAQ Chatbot")
    print("Ask me about the internship. Type 'quit' to exit.")
    print("=" * 64)
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            return
        if not user_text:
            continue
        if user_text.lower() in {"quit", "exit", "bye"}:
            print("Bot: Goodbye, and good luck with your internship!")
            return
        answer, _score = bot.answer(user_text)
        print(f"Bot: {answer}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CodeAlpha FAQ chatbot (TF-IDF).")
    parser.add_argument(
        "--demo", action="store_true", help="Run scripted demo questions and exit."
    )
    args = parser.parse_args(argv)

    bot = FaqChatbot(FAQ_DATA)
    if args.demo:
        run_demo(bot)
    else:
        run_chat(bot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
