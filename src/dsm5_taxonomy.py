"""
DSM-5 and PHQ-9 Diagnostic Symptom Taxonomy Module.
Maps explainability token attributions (from SHAP, LIME, Integrated Gradients)
to standardized psychiatric symptom dimensions for clinical grounding.
"""

from typing import Dict, List, Tuple
import re
from collections import defaultdict


# DSM-5 Major Depressive Disorder (MDD) 9 Clinical Criteria
DSM5_SYMPTOM_DIMENSIONS = {
    "Depressed Mood": {
        "description": "Persistent feelings of sadness, emptiness, hopelessness, tearfulness.",
        "keywords": {
            "depressed", "depression", "sad", "sadness", "unhappy", "hopeless", "crying",
            "tears", "misery", "miserable", "sorrow", "grief", "gloomy", "heartbroken",
            "down", "blue", "despair", "darkness", "empty", "hurting", "pain", "numb"
        },
        "weight": 1.0
    },
    "Anhedonia / Loss of Interest": {
        "description": "Markedly diminished interest or pleasure in all or almost all activities.",
        "keywords": {
            "bored", "boring", "apathetic", "apathy", "nothing", "pointless", "meaningless",
            "hobby", "passion", "lost interest", "don't care", "dont care", "disconnected",
            "detached", "withdrawn", "isolation", "isolated", "alone", "lonely", "loneliness"
        },
        "weight": 1.0
    },
    "Sleep Disturbance": {
        "description": "Insomnia (difficulty falling/staying asleep) or hypersomnia nearly every day.",
        "keywords": {
            "insomnia", "sleepless", "awake", "cant sleep", "can't sleep", "sleep", "sleeping",
            "tired", "exhausted", "nightmare", "nightmares", "bed", "all night", "3am", "4am",
            "oversleep", "drowsy", "restless", "wake up", "waking"
        },
        "weight": 0.9
    },
    "Fatigue / Energy Loss": {
        "description": "Fatigue or loss of energy nearly every day; chronic exhaustion.",
        "keywords": {
            "tired", "fatigue", "fatigued", "exhausted", "exhaustion", "no energy", "drained",
            "weary", "sluggish", "burnout", "burned out", "weak", "heavy", "lethargic", "slow"
        },
        "weight": 0.9
    },
    "Worthlessness & Excessive Guilt": {
        "description": "Feelings of worthlessness or excessive, inappropriate guilt or self-blame.",
        "keywords": {
            "worthless", "useless", "failure", "hate myself", "guilt", "guilty", "blame",
            "burden", "sorry", "apologize", "pathetic", "loser", "waste", "shame", "ashamed",
            "disgusting", "disappointment", "ruined", "fault"
        },
        "weight": 1.0
    },
    "Executive / Cognitive Dysfunction": {
        "description": "Diminished ability to think, concentrate, or make decisions.",
        "keywords": {
            "cant focus", "can't focus", "distracted", "foggy", "brain fog", "confused",
            "memory", "forget", "indecisive", "overwhelmed", "chaotic", "mind racing",
            "stuck", "cant think", "can't think", "paralyzed"
        },
        "weight": 0.8
    },
    "Psychomotor Agitation / Anxiety": {
        "description": "Noticeable restlessness or being slowed down, intense tension or anxiety.",
        "keywords": {
            "anxiety", "anxious", "panic", "panicking", "panic attack", "nervous", "shaking",
            "terrified", "scared", "fear", "freaking out", "dread", "tense", "restless",
            "stress", "stressed", "overwhelmed"
        },
        "weight": 0.9
    },
    "Suicidal Ideation / Self-Harm": {
        "description": "Recurrent thoughts of death, suicidal ideation, or desire to self-harm.",
        "keywords": {
            "suicide", "suicidal", "kill myself", "end it", "want to die", "death", "die",
            "ending it all", "give up", "giving up", "no reason to live", "better off without me",
            "self harm", "cut", "cutting", "overdose"
        },
        "weight": 1.2
    }
}


def map_tokens_to_dsm5(token_scores: Dict[str, float]) -> Dict[str, Dict]:
    """
    Project token-level attribution scores (SHAP / Integrated Gradients)
    onto the 8 clinical DSM-5 symptom dimensions.
    
    Args:
        token_scores: Dictionary of token -> attribution weight (positive values indicate depression risk).
        
    Returns:
        Dictionary containing per-dimension aggregated scores, normalized intensities, and driving tokens.
    """
    dimension_scores = defaultdict(float)
    dimension_evidence = defaultdict(list)
    
    for token, score in token_scores.items():
        clean_token = token.lower().strip(" #@.,!?\"'’")
        if not clean_token or score <= 0:
            continue
            
        for dim_name, info in DSM5_SYMPTOM_DIMENSIONS.items():
            # Check direct match or substring
            matched = False
            if clean_token in info["keywords"]:
                matched = True
            else:
                for kw in info["keywords"]:
                    if len(kw) > 3 and (clean_token.startswith(kw) or kw.startswith(clean_token)):
                        matched = True
                        break
            
            if matched:
                weighted_contrib = score * info["weight"]
                dimension_scores[dim_name] += weighted_contrib
                dimension_evidence[dim_name].append((token, round(score, 4)))

    total_score = sum(dimension_scores.values()) or 1.0
    
    profile = {}
    for dim_name, info in DSM5_SYMPTOM_DIMENSIONS.items():
        raw_val = dimension_scores[dim_name]
        norm_val = round((raw_val / total_score) * 100, 2) if total_score > 0 else 0.0
        
        # Sort contributing tokens by weight
        evidence = sorted(dimension_evidence[dim_name], key=lambda x: x[1], reverse=True)
        
        profile[dim_name] = {
            "raw_attribution": round(raw_val, 4),
            "percentage_intensity": norm_val,
            "description": info["description"],
            "top_contributing_tokens": evidence[:5]
        }
        
    return profile


def compute_clinical_grounding_score(token_scores: Dict[str, float]) -> float:
    """
    Computes the proportion of top-k model attributions that correspond to
    recognized clinical symptoms vs superficial social media tokens.
    
    Returns a score between 0.0 (pure shortcut learning) and 1.0 (fully clinically grounded).
    """
    if not token_scores:
        return 0.0
        
    all_clinical_keywords = set()
    for info in DSM5_SYMPTOM_DIMENSIONS.values():
        all_clinical_keywords.update(info["keywords"])
        
    clinical_mass = 0.0
    total_positive_mass = 0.0
    
    for token, score in token_scores.items():
        if score <= 0:
            continue
        clean_token = token.lower().strip(" #@.,!?\"'’")
        total_positive_mass += score
        
        if clean_token in all_clinical_keywords or any(kw in clean_token for kw in all_clinical_keywords if len(kw) > 3):
            clinical_mass += score
            
    if total_positive_mass == 0:
        return 0.0
        
    return round(clinical_mass / total_positive_mass, 4)
