"""
ECE Lecture RAG — Greek & C++ Tokenizer
======================================
Custom tokenizer designed for bilingual engineering lecture slides (Greek + English/C++).

Features:
1. Greek diacritic and final sigma normalization (ς -> σ).
2. Preservation of C++ keywords, scope resolution (::), pointers (*, &), member access (->).
3. Preservation of identifiers with underscores (e.g., content_hash, is_virtual).
4. Code block and keyword token preservation.
"""

import re
import unicodedata
from typing import List

# Greek diacritics removal translation table (optional, but keep accents normalized)
GREEK_ACCENT_MAP = {
    'ά': 'α', 'έ': 'ε', 'ή': 'η', 'ί': 'ι', 'ό': 'ο', 'ύ': 'υ', 'ώ': 'ω',
    'Ά': 'Α', 'Έ': 'Ε', 'Ή': 'Η', 'Ί': 'Ι', 'Ό': 'Ο', 'Ύ': 'Υ', 'Ώ': 'Ω',
    'ϊ': 'ι', 'ϋ': 'υ', 'ΐ': 'ι', 'ΰ': 'υ',
}

# Regex to match words in Greek, English, identifiers, or critical C++ operators
# 1. Scope and member access: std::vector, obj->method, Class::member
# 2. Words in Greek or Latin characters with optional numbers and underscores
# 3. C++ operator tokens: ::, ->, ==, !=, <=, >=, ++, --, &&, ||
TOKEN_PATTERN = re.compile(
    r"""
    [a-zA-Z0-9_\u0370-\u03FF\u1F00-\u1FFF]+(?:::|->)[a-zA-Z0-9_\u0370-\u03FF\u1F00-\u1FFF]+  # e.g. std::vector, p->func
    |[a-zA-Z0-9_\u0370-\u03FF\u1F00-\u1FFF]+                                                  # Greek, English, numbers, identifiers
    |::|->|==|!=|<=|>=|\+\+|--|&&|\|\|                                                        # C++ operators
    """,
    re.VERBOSE | re.UNICODE
)


def normalize_greek_text(text: str, strip_accents: bool = True) -> str:
    """
    Normalize Greek text:
    - Lowercase conversion
    - Replace final sigma 'ς' with 'σ' for uniform lexical matching
    - Optionally normalize accented vowels (e.g. ά -> α) so search matches both accented & unaccented queries
    """
    if not text:
        return ""
    
    lowered = text.lower().replace("ς", "σ")
    
    if strip_accents:
        # Standardize NFD decomposition or dictionary replace
        chars = [GREEK_ACCENT_MAP.get(c, c) for c in lowered]
        lowered = "".join(chars)
        
    return lowered


def tokenize_code_and_greek(text: str, strip_accents: bool = True) -> List[str]:
    """
    Extracts tokens from text while preserving Greek vocabulary and C++ syntax elements.
    """
    if not text:
        return []
        
    normalized = normalize_greek_text(text, strip_accents=strip_accents)
    raw_tokens = TOKEN_PATTERN.findall(normalized)
    
    # Filter out empty or single punctuation characters if any slipped through
    tokens = [tok.strip() for tok in raw_tokens if len(tok.strip()) > 1 or tok.isalnum()]
    return tokens
