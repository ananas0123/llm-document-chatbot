"""Run the chatbot demo — no API key, no installs, Python 3.10+.

Usage:
    python demo.py                # scripted FR/EN questions + one unknown
    python demo.py --chat         # interactive CLI
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.chatbot import DocumentChatbot

DOCS = Path(__file__).parent / "sample_docs"

QUESTIONS = [
    "Quel est le délai de livraison pour Marrakech ?",
    "How many days do I have to return an item?",
    "Quels sont vos horaires d'ouverture ?",
    "What payment methods do you accept?",
    "Quelle est la météo demain à Agadir ?",  # not in the docs -> "je ne sais pas"
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat", action="store_true", help="interactive mode")
    args = parser.parse_args()

    bot = DocumentChatbot(DOCS)
    print(f"Loaded {len(bot.chunks)} chunks from {DOCS.name}/ "
          f"(local TF-IDF mode, no API key)\n")

    if args.chat:
        print("Posez une question / Ask a question (Ctrl+C to quit)\n")
        while True:
            try:
                question = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if question:
                print(bot.answer(question).text, "\n")
    else:
        for question in QUESTIONS:
            answer = bot.answer(question)
            print(f"Q: {question}")
            print(f"A: {answer.text}")
            print(f"   (confidence {answer.confidence:.2f})\n")


if __name__ == "__main__":
    main()
