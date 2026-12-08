"""Text normalization, contraction handling, and negation-preserving tokenization."""

from __future__ import annotations

import re
import unicodedata

# Matches:
# - standalone n't negation token (from "is n't" / normalized "isn't")
# - clitic contractions ('s, 're, 've, 'll, 'd, 'm)
# - alphanumeric words optionally containing internal hyphens or apostrophes (e.g. fifteen-year-old, o'clock)
# - sentiment punctuation (! and ?)
WORD_TOKEN_PATTERN = r"(?u)(?:n't|'[a-z]+|[a-z0-9]+(?:[-'][a-z0-9]+)*|[!?])"
_WORD_TOKEN_RE = re.compile(WORD_TOKEN_PATTERN)

_MULTI_SPACE_RE = re.compile(r"\s+")
_NT_IRREGULAR_PATTERNS = [
    (re.compile(r"\bcan\s*'t\b|\bca\s+n't\b|\bcan't\b"), "can n't"),
    (re.compile(r"\bwon\s*'t\b|\bwo\s+n't\b|\bwon't\b"), "will n't"),
    (re.compile(r"\bshan\s*'t\b|\bsha\s+n't\b|\bshan't\b"), "shall n't"),
    (re.compile(r"\bain't\b|\bai\s+n't\b"), "ai n't"),
]
_NT_GENERAL_RE = re.compile(r"\b([a-z0-9]+)\s*n't\b")
_CLITIC_RE = re.compile(r"\b([a-z0-9]+)\s*'(s|re|ve|ll|d|m)\b")
_PUNCT_SPACE_RE = re.compile(r"([!?])")


def audit_normalization_key(text: str) -> str:
    """Return NFKC + casefolded + single-spaced key for duplicate and leakage auditing."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.casefold()
    return _MULTI_SPACE_RE.sub(" ", normalized).strip()


def preprocess_text(text: str) -> str:
    """Normalize text while preserving negation cues, contractions, and !/? punctuation.

    SST-2 stores contractions with PTB spacing (e.g. ``is n't``, ``ca n't``, ``it 's``),
    whereas user inputs use joined forms (``isn't``, ``can't``, ``it's``). This preprocessor
    maps both representations to a single consistent form so word n-grams match identically.
    """
    if not isinstance(text, str):
        text = str(text)

    s = unicodedata.normalize("NFKC", text)
    s = (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("`", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    s = s.lower()
    s = _MULTI_SPACE_RE.sub(" ", s).strip()

    for pattern, replacement in _NT_IRREGULAR_PATTERNS:
        s = pattern.sub(replacement, s)

    s = _NT_GENERAL_RE.sub(r"\1 n't", s)
    s = _CLITIC_RE.sub(r"\1 '\2", s)
    s = _PUNCT_SPACE_RE.sub(r" \1 ", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def tokenize_words(text: str) -> list[str]:
    """Apply ``preprocess_text`` and extract word/contraction/punctuation tokens."""
    return _WORD_TOKEN_RE.findall(preprocess_text(text))


def get_tokenizer_documentation() -> dict[str, object]:
    """Return structured documentation and live examples of negation tokenization."""
    probes = [
        "This movie isn't good!",
        "This movie is n't good !",
        "It's not boring, though it won't amaze everyone?",
        "They ca n't generate enough heat.",
        "They can't generate enough heat.",
    ]
    return {
        "preprocessor": "NFKC, curly-quote normalization, lowercasing, whitespace cleanup, PTB/joined contraction unification",
        "token_pattern": WORD_TOKEN_PATTERN,
        "stopwords_removed": False,
        "preserves_negations": ["not", "n't", "never", "no", "neither", "nor", "nothing"],
        "preserves_sentiment_punctuation": ["!", "?"],
        "probe_examples": [
            {
                "input": text,
                "preprocessed": preprocess_text(text),
                "tokens": tokenize_words(text),
            }
            for text in probes
        ],
    }
