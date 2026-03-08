# AI Text Summarization Tool

A Python-based NLP project that creates an **extractive summary** from long text.

## Project Overview

This project takes a long paragraph (or text file), preprocesses the content using Natural Language Processing (NLP), and produces a concise summary by selecting the most important sentences.

Project structure:

- `summarizer.py` - Main program with NLP preprocessing, TF-IDF scoring, and CLI
- `requirements.txt` - Python dependencies
- `sample_text.txt` - Example input text
- `README.md` - Project documentation

## How the Summarization Works

The summarizer follows these steps:

1. **Input Handling**
   - Accepts text from the command line (`--text`), a file (`--file`), or interactive input.

2. **Preprocessing (NLP)**
   - Convert text to lowercase
   - Tokenize text into sentences and words
   - Remove English stopwords
   - Remove punctuation / non-alphabetic tokens

3. **TF-IDF Sentence Scoring**
   - Convert each preprocessed sentence into a TF-IDF vector
   - Compute sentence importance score by summing TF-IDF values for each sentence

4. **Extractive Summary Generation**
   - Select top important sentences
   - Preserve original sentence order
   - Combine them into the final concise summary

## How to Run the Program

### 1) Create and activate a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Run with sample text file

```bash
python summarizer.py sample_text.txt --num-sentences 2
```

or

```bash
python summarizer.py --file sample_text.txt --num-sentences 2
```

### 4) Run with direct text input

```bash
python summarizer.py --text "Your long paragraph goes here..." --num-sentences 3
```

### 5) Run in interactive mode (bonus CLI)

```bash
python summarizer.py
```

Then paste text when prompted.

## Output

The program displays:

- **Original text**
- **Generated summary**

## Example Output

Original Text (excerpt):

Artificial Intelligence (AI) is transforming industries across the globe. In healthcare, AI helps doctors detect diseases earlier and more accurately. Businesses use AI to automate repetitive tasks and improve customer service.

Generated Summary:

Businesses use AI to automate repetitive tasks, improve customer service with chatbots, and make data-driven decisions faster than ever before. As AI technologies continue to evolve, organizations and governments must work together to ensure they are used responsibly and fairly.

## GitHub/Resume-Friendly Highlights

- Extractive summarization using **TF-IDF sentence ranking**
- NLP preprocessing pipeline with tokenization and filtering
- Clean CLI supporting file, direct text, and interactive modes
- Lightweight, reproducible setup via `requirements.txt`

---

Built with: `nltk`, `scikit-learn`, and `numpy`.
