#!/usr/bin/env python3
"""
text_cleaner.py

Efficient text cleaner and full-sentence extractor.

Pipeline per file:
0. Load bytes, decode UTF-8 or fallback to CP1252.
1. Drop lines whose non‐digit skeleton appears multiple times.
2. Drop lines containing runs of 4+ single letters (any case) separated by whitespace.
3. Remove all characters except Unicode letters, digits, punctuation, whitespace.
4. Replace newlines with spaces.
5. Remove spaces after hyphens before words.
6. Collapse multiple spaces into one.
7. Use spaCy Sentencizer to split into sentences.
8. Write only sentences that start with a capital, end in .!?…‽— (plus closing quotes/brackets),
   and have ≥2 words. Each on its own line in cleaned_texts/.
"""

import pathlib
import re
import unicodedata
import spacy
from collections import defaultdict

# ─────────── Directories ───────────

RAW_DIR     = pathlib.Path('raw_texts')
CLEANED_DIR = pathlib.Path('cleaned_texts')

# ─────────── Regex Patterns ───────────

DIGITS_RE            = re.compile(r'\d+')
# Match any line containing 4+ single letters separated by whitespace, any case
SPACED_LETTER_RE     = re.compile(r'\b(?:[A-Za-z](?:\s+[A-Za-z]){3,})\b', flags=re.IGNORECASE)

PUNCT_CHARS          = re.escape(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~""")
CLEAN_RE             = re.compile(rf'[^\w{PUNCT_CHARS}\s]', flags=re.UNICODE)

HYPHEN_SPACE_RE      = re.compile(r'([A-Za-zÀ-ÖØ-öø-ÿ])-\s+([A-Za-zÀ-ÖØ-öø-ÿ])')

MULTI_SPACE_RE       = re.compile(r' {2,}')

FULL_SENT_RE         = re.compile(
    r"^[A-Z][\s\S]*?(?:[\.!\?…‽—]+)(?:['\"’”\)\]\}»]*)$"
)

# ─────────── spaCy Setup ───────────

nlp = spacy.blank('en')
nlp.add_pipe('sentencizer')
nlp.max_length = 2_000_000

# ─────────── Helper Functions ───────────

def load_text(path: pathlib.Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        return data.decode('cp1252', errors='replace')

def drop_numeric_variants(text: str) -> str:
    lines = text.splitlines()
    skeletons = defaultdict(int)
    for ln in lines:
        key = DIGITS_RE.sub('', ln.strip())
        skeletons[key] += 1
    return '\n'.join(
        ln for ln in lines
        if skeletons[DIGITS_RE.sub('', ln.strip())] == 1
    )

def drop_spaced_letter_lines(text: str) -> str:
    lines = text.splitlines()
    return '\n'.join(ln for ln in lines if not SPACED_LETTER_RE.search(ln))

def clean_text(text: str) -> str:
    # 1. strip numeric‐variant headers
    text = drop_numeric_variants(text)
    # 2. strip spaced‐letter headers
    text = drop_spaced_letter_lines(text)
    # 3. normalize unicode
    text = unicodedata.normalize('NFC', text)
    # 4. remove unwanted chars
    text = CLEAN_RE.sub('', text)
    # 5. drop underscores
    text = text.replace('_', '')
    # 6. newlines → spaces
    text = text.replace('\n', '')
    # 7. fix hyphens broken by space
    text = HYPHEN_SPACE_RE.sub(r'\1\2', text)
    # 8. collapse spaces
    text = MULTI_SPACE_RE.sub(' ', text)
    return text.strip()

def extract_sentences(text: str) -> list[str]:
    if len(text) > nlp.max_length:
        nlp.max_length = len(text) + 100
    doc = nlp(text)
    out = []
    for sent in doc.sents:
        s = sent.text.strip()
        if FULL_SENT_RE.match(s) and len(s.split()) >= 2:
            out.append(s)
    return out

# ─────────── File Processing ───────────

def process_file(path: pathlib.Path):
    raw = load_text(path)
    cleaned = clean_text(raw)
    sents = extract_sentences(cleaned)
    out_path = CLEANED_DIR / path.name
    out_path.write_text('\n'.join(sents), encoding='utf-8')
    print(f'Processed {path.name}: {len(sents)} sentences')

def main():
    if not RAW_DIR.exists():
        raise RuntimeError("Create 'raw_texts/' and add .txt files.")
    CLEANED_DIR.mkdir(exist_ok=True)
    for path in RAW_DIR.glob('*.txt'):
        process_file(path)

if __name__ == '__main__':
    main()
