"""
Quantitative Explainable AI (XAI) Faithfulness & Stability Metrics.
Implements:
1. Comprehensiveness (impact of removing top-k important tokens)
2. Sufficiency (impact of keeping ONLY top-k important tokens)
3. Explanation Stability Score (Jaccard similarity of top-k tokens under noise)
"""

import numpy as np
from typing import List, Dict, Callable, Tuple, Set


def compute_comprehensiveness(
    original_text: str,
    top_k_tokens: List[str],
    predict_proba_fn: Callable[[List[str]], np.ndarray],
    target_class: int = 1
) -> float:
    """
    Comprehensiveness: P(y|x) - P(y|x \ top_k)
    A high score means the flagged tokens were truly crucial to the model's decision.
    """
    orig_prob = predict_proba_fn([original_text])[0, target_class]
    
    # Remove top-k tokens from text
    tokens = original_text.split()
    top_k_set = set(t.lower().strip(" #@.,!?\"'’") for t in top_k_tokens)
    masked_words = [w for w in tokens if w.lower().strip(" #@.,!?\"'’") not in top_k_set]
    masked_text = " ".join(masked_words) if masked_words else "[EMPTY]"
    
    masked_prob = predict_proba_fn([masked_text])[0, target_class]
    comprehensiveness = orig_prob - masked_prob
    return float(round(comprehensiveness, 4))


def compute_sufficiency(
    original_text: str,
    top_k_tokens: List[str],
    predict_proba_fn: Callable[[List[str]], np.ndarray],
    target_class: int = 1
) -> float:
    """
    Sufficiency: P(y|x) - P(y|top_k)
    A score close to 0 (or small positive) means top-k tokens alone are sufficient to retain the prediction.
    """
    orig_prob = predict_proba_fn([original_text])[0, target_class]
    
    # Keep ONLY top-k tokens in text
    tokens = original_text.split()
    top_k_set = set(t.lower().strip(" #@.,!?\"'’") for t in top_k_tokens)
    sufficient_words = [w for w in tokens if w.lower().strip(" #@.,!?\"'’") in top_k_set]
    sufficient_text = " ".join(sufficient_words) if sufficient_words else "[EMPTY]"
    
    suff_prob = predict_proba_fn([sufficient_text])[0, target_class]
    sufficiency = orig_prob - suff_prob
    return float(round(sufficiency, 4))


def compute_explanation_stability(
    top_k_orig: List[str],
    top_k_perturbed: List[str]
) -> float:
    """
    Jaccard overlap of top-k tokens before and after perturbation.
    1.0 means perfectly stable explanation; 0.0 means completely fragile/unstable.
    """
    set1 = set(t.lower().strip(" #@.,!?\"'’") for t in top_k_orig)
    set2 = set(t.lower().strip(" #@.,!?\"'’") for t in top_k_perturbed)
    
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    if union == 0:
        return 1.0
    return float(round(intersection / union, 4))
