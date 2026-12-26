
"""Preprocessing / Conflation module for the IR search engine.

Handles tokenization, stopword removal, and Porter stemming
to normalize raw document and query text into indexable terms.
"""

import re
from nltk.stem import PorterStemmer


# Initialize the Porter Stemmer
stemmer = PorterStemmer()


# Minimal English stopword list.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "this", "but", "they",
    "have", "had", "what", "which", "when", "where", "who", "whom",
    "whose", "why", "how", "all", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "so", "than", "too", "very", "just", "can", "could",
    "should", "i", "me", "my", "myself", "we", "our", "ours",
    "ourselves", "you", "your", "yours", "yourself", "yourselves",
}


def tokenize(text):
    """Lowercase text and split into alphanumeric tokens.

    Args:
        text: Raw string.

    Returns:
        list of lowercase alphanumeric tokens.
    """
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    return tokens


def remove_stopwords(tokens, stopwords=STOPWORDS):
    """Remove stopwords from a token list.

    Args:
        tokens: list of token strings.
        stopwords: set of stopword strings to exclude.

    Returns:
        list of tokens with stopwords removed.
    """
    return [t for t in tokens if t not in stopwords]


def stem(token):
    """Apply the Porter Stemming Algorithm.

    Reduces words to their stems using a series of
    linguistic suffix-reduction rules.

    Args:
        token: A single token string.

    Returns:
        Stemmed token string.
    """
    return stemmer.stem(token)


def preprocess(text, stopwords=STOPWORDS, use_stemming=True):
    """Full preprocessing pipeline: tokenize -> remove stopwords -> stem.

    Args:
        text: Raw string.
        stopwords: set of stopword strings.
        use_stemming: whether to apply Porter stemming.

    Returns:
        list of normalized term strings.
    """
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens, stopwords)

    if use_stemming:
        tokens = [stem(t) for t in tokens]

    return tokens
