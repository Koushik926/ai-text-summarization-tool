"""
AI Text Summarization Tool
--------------------------
An extractive text summarizer using NLP preprocessing + TF-IDF sentence scoring.

Features:
- Accepts direct text input or a text file
- Preprocesses text (lowercase, tokenization, stopword + punctuation removal)
- Scores sentence importance with TF-IDF
- Returns top important sentences as a concise summary
"""

import argparse
import string
from pathlib import Path

import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer


# Ensure required NLTK resources are available.
# We try to find each resource first, then download only if missing.
def ensure_nltk_resources() -> None:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]

    for path_name, download_name in resources:
        try:
            nltk.data.find(path_name)
        except LookupError:
            nltk.download(download_name, quiet=True)


# Preprocess a sentence using basic NLP steps:
# 1) lowercase
# 2) tokenize words
# 3) remove stopwords
# 4) remove punctuation / non-alphabetic tokens
def preprocess_sentence(sentence: str, stop_words: set[str]) -> str:
    sentence = sentence.lower()
    words = word_tokenize(sentence)

    cleaned_words = [
        word
        for word in words
        if word.isalpha() and word not in stop_words and word not in string.punctuation
    ]

    return " ".join(cleaned_words)


# Build an extractive summary by scoring each sentence with TF-IDF.
# We select the top N scoring sentences and keep original order for readability.
def summarize_text(text: str, num_sentences: int = 3) -> str:
    if num_sentences <= 0:
        raise ValueError("num_sentences must be greater than 0.")

    # Split text into sentences (original sentences are preserved for final output).
    sentences = sent_tokenize(text)

    if not sentences:
        return ""

    # If the text has fewer sentences than requested, return as-is.
    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    stop_words = set(stopwords.words("english"))

    # Preprocess each sentence for vectorization.
    processed_sentences = [preprocess_sentence(sentence, stop_words) for sentence in sentences]

    # Replace empty processed sentences with placeholder token
    # so TF-IDF can still build a valid matrix.
    safe_processed_sentences = [s if s.strip() else "emptytoken" for s in processed_sentences]

    # Build TF-IDF matrix (rows = sentences, columns = terms).
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(safe_processed_sentences)

    # Sentence importance score = sum of TF-IDF values in each sentence row.
    sentence_scores = tfidf_matrix.sum(axis=1).A1

    # Select indices of top-scoring sentences using numpy.
    top_indices = np.argsort(sentence_scores)[-num_sentences:]

    # Keep summary sentences in original document order.
    top_indices = sorted(top_indices)

    summary_sentences = [sentences[i] for i in top_indices]
    return " ".join(summary_sentences)


# Read text from file path.
def read_text_file(file_path: str) -> str:
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    return path.read_text(encoding="utf-8")


# Simple CLI entry point.
def main() -> None:
    ensure_nltk_resources()

    parser = argparse.ArgumentParser(description="AI Text Summarization Tool (Extractive TF-IDF)")
    parser.add_argument(
        "input_file",
        nargs="?",
        help="Optional positional path to a .txt file (e.g., python summarizer.py sample_text.txt)",
    )
    parser.add_argument("--text", type=str, help="Direct input text to summarize")
    parser.add_argument("--file", type=str, help="Path to a .txt file to summarize")
    parser.add_argument(
        "--num-sentences",
        type=int,
        default=3,
        help="Number of top important sentences to include in the summary (default: 3)",
    )

    args = parser.parse_args()
    file_arg = args.file or args.input_file

    if args.num_sentences <= 0:
        raise ValueError("--num-sentences must be greater than 0.")

    if args.text and file_arg:
        raise ValueError("Please provide either text input or a file path, not both.")

    if args.text:
        original_text = args.text.strip()
    elif file_arg:
        original_text = read_text_file(file_arg).strip()
    else:
        # Bonus interactive mode for quick command-line usage.
        original_text = input("Paste your text and press Enter: ").strip()

    if not original_text:
        raise ValueError("No input text provided.")

    summary = summarize_text(original_text, num_sentences=args.num_sentences)

    print("\n" + "=" * 80)
    print("ORIGINAL TEXT")
    print("=" * 80)
    print(original_text)

    print("\n" + "=" * 80)
    print("GENERATED SUMMARY")
    print("=" * 80)
    print(summary if summary else "(Summary could not be generated)")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
