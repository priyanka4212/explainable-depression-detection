"""
Adversarial & Social Media Robustness Perturbation Suite.
Evaluates model degradation and explanation stability under:
1. Keyboard typos & character noise
2. Social media slang & abbreviation expansion/contraction
3. Leetspeak / intentional obfuscation
4. Punctuation changes & informal syntax
5. Hashtag stripping
"""

import random
import re
from typing import List, Dict

# QWERTY adjacent keyboard map for realistic typos
KEYBOARD_ADJACENT = {
    'q': 'wasa', 'w': 'qase', 'e': 'wsdr', 'r': 'edft', 't': 'rfgy', 'y': 'tghu',
    'u': 'yhji', 'i': 'ujko', 'o': 'iklp', 'p': 'ol',
    'a': 'qwsz', 's': 'awedxz', 'd': 'serfcx', 'f': 'drtgvc', 'g': 'ftyhbv',
    'h': 'gyujnb', 'j': 'huikmn', 'k': 'jiolm', 'l': 'kop',
    'z': 'asx', 'x': 'zsdc', 'c': 'xdfv', 'v': 'cfgb', 'b': 'vghn', 'n': 'bhjm', 'm': 'njk'
}

SLANG_DICTIONARY = {
    "u": "you", "ur": "your", "r": "are", "idk": "i don't know", "tbh": "to be honest",
    "imo": "in my opinion", "imho": "in my humble opinion", "ngl": "not gonna lie",
    "smh": "shaking my head", "rn": "right now", "bc": "because", "cuz": "because",
    "b/c": "because", "w/e": "whatever", "omg": "oh my god", "fml": "fuck my life",
    "irl": "in real life", "dm": "direct message", "pls": "please", "plz": "please",
    "thx": "thanks", "ty": "thank you", "afaik": "as far as i know", "btw": "by the way"
}

LEET_MAP = {'e': '3', 'a': '4', 'i': '1', 'o': '0', 's': '5', 't': '7'}


def inject_typos(text: str, typo_rate: float = 0.08, random_state: int = 42) -> str:
    """Simulates realistic QWERTY keyboard typos."""
    rng = random.Random(random_state)
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch.lower() in KEYBOARD_ADJACENT and rng.random() < typo_rate:
            replacements = KEYBOARD_ADJACENT[ch.lower()]
            new_char = rng.choice(replacements)
            chars[i] = new_char.upper() if ch.isupper() else new_char
    return "".join(chars)


def apply_leetspeak(text: str, leet_rate: float = 0.15, random_state: int = 42) -> str:
    """Simulates social media leetspeak obfuscation."""
    rng = random.Random(random_state)
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch.lower() in LEET_MAP and rng.random() < leet_rate:
            chars[i] = LEET_MAP[ch.lower()]
    return "".join(chars)


def expand_slang(text: str) -> str:
    """Normalizes informal abbreviations to full expressions."""
    words = text.split()
    expanded = [SLANG_DICTIONARY.get(w.lower(), w) for w in words]
    return " ".join(expanded)


def strip_hashtags(text: str) -> str:
    """Removes leading '#' symbol while preserving words, or removes hashtag words."""
    # Keeps word content without hashtag symbol
    return re.sub(r'#(\w+)', r'\1', text)


def perturb_text_suite(text: str, seed: int = 42) -> Dict[str, str]:
    """
    Generates a full suite of perturbed texts for robustness testing.
    """
    return {
        "original": text,
        "typos_light": inject_typos(text, typo_rate=0.05, random_state=seed),
        "typos_heavy": inject_typos(text, typo_rate=0.12, random_state=seed),
        "leetspeak": apply_leetspeak(text, leet_rate=0.20, random_state=seed),
        "slang_normalized": expand_slang(text),
        "hashtags_stripped": strip_hashtags(text)
    }
