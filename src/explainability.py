"""
Explainability Engine (XAI) for Depression Risk Detection.
Provides:
1. LIME (Local Interpretable Model-agnostic Explanations)
2. Exact Linear Attribution for TF-IDF + Logistic Regression
3. Gradient / Attention token attribution for Deep Models
4. Automatic projection into clinical DSM-5 symptom dimensions
"""

import numpy as np
from typing import Dict, List, Tuple, Callable
from lime.lime_text import LimeTextExplainer
from src.dsm5_taxonomy import map_tokens_to_dsm5, compute_clinical_grounding_score


class DepressionExplainer:
    """Unified explainability interface with clinical DSM-5 projection."""
    
    def __init__(self, class_names: List[str] = None):
        self.class_names = class_names or ["Not Depressed", "Depressed"]
        self.lime_explainer = LimeTextExplainer(
            class_names=self.class_names,
            bow=False,
            split_expression=r'\W+'
        )
        
    def explain_with_lime(
        self,
        text: str,
        predict_proba_fn: Callable[[List[str]], np.ndarray],
        num_features: int = 10,
        num_samples: int = 500
    ) -> Dict:
        """
        Generates LIME explanation and projects onto DSM-5 dimensions.
        """
        exp = self.lime_explainer.explain_instance(
            text,
            predict_proba_fn,
            num_features=num_features,
            num_samples=num_samples,
            labels=[1]
        )
        
        # Raw token weights for class 1 (depressed)
        lime_list = exp.as_list(label=1)
        token_weights = {word: float(weight) for word, weight in lime_list}
        
        # Project onto DSM-5 criteria
        dsm5_profile = map_tokens_to_dsm5(token_weights)
        grounding_score = compute_clinical_grounding_score(token_weights)
        
        # Prediction probabilities
        probs = predict_proba_fn([text])[0]
        
        return {
            "prediction_probs": {name: float(probs[i]) for i, name in enumerate(self.class_names)},
            "token_attributions": lime_list,
            "dsm5_symptom_profile": dsm5_profile,
            "clinical_grounding_score": grounding_score,
            "predicted_class": self.class_names[int(np.argmax(probs))]
        }
        
    def explain_linear_model(
        self,
        text: str,
        tfidf_model,
        num_features: int = 10
    ) -> Dict:
        """
        Direct exact attribution for TF-IDF + Logistic Regression baseline.
        """
        vec = tfidf_model.vectorizer
        clf = tfidf_model.model
        feature_names = np.array(vec.get_feature_names_out())
        coefs = clf.coef_[0]
        
        # Transform single document
        X = vec.transform([text])
        nonzero_idx = X.nonzero()[1]
        
        token_weights = {}
        for idx in nonzero_idx:
            word = feature_names[idx]
            tfidf_val = X[0, idx]
            impact = tfidf_val * coefs[idx]
            token_weights[word] = float(impact)
            
        sorted_weights = sorted(token_weights.items(), key=lambda x: x[1], reverse=True)
        top_tokens = sorted_weights[:num_features]
        
        # Project into DSM-5 criteria
        dsm5_profile = map_tokens_to_dsm5(dict(top_tokens))
        grounding_score = compute_clinical_grounding_score(dict(top_tokens))
        
        probs = tfidf_model.predict_proba([text])[0]
        raw_prob_dep = float(probs[1]) if len(probs) > 1 else float(probs[0])
        
        calibration = evaluate_clinical_calibration(text, raw_prob_dep, dsm5_profile)
        
        return {
            "prediction_probs": {name: float(probs[i]) for i, name in enumerate(self.class_names)},
            "token_attributions": top_tokens,
            "dsm5_symptom_profile": dsm5_profile,
            "clinical_grounding_score": grounding_score,
            "predicted_class": self.class_names[int(np.argmax(probs))],
            "calibration": calibration
        }


POSITIVE_WORDS = {
    'happy', 'joy', 'glad', 'delighted', 'excited', 'wonderful', 'great', 'awesome',
    'fantastic', 'amazing', 'blessed', 'grateful', 'love', 'productive', 'fun',
    'cheerful', 'content', 'satisfied', 'good', 'best', 'smile', 'smiling', 'laugh',
    'peaceful', 'thrilled', 'celebrating', 'celebration', 'radiant', 'fine', 'ok', 'okay'
}
NEGATION_WORDS = {'not', 'never', 'no', 'dont', "don't", 'cant', "can't", 'wont', "won't", 'hardly', 'barely', 'without'}


def evaluate_clinical_calibration(text: str, raw_prob_depressed: float, dsm5_profile: Dict) -> Dict:
    """
    Evaluates whether raw ML probability suffers from superficial dataset artifacts
    and applies clinical evidence grounding & valence calibration.
    """
    text_lower = text.lower()
    words = text_lower.split()
    
    # Count active DSM-5 symptoms
    active_symptoms = [
        dim for dim, info in dsm5_profile.items()
        if info.get("percentage_intensity", 0) > 0
    ]
    symptom_count = len(active_symptoms)
    
    # Count un-negated positive valence words
    pos_words_found = []
    for i, w in enumerate(words):
        clean_w = w.strip('.,!?\"\'')
        if clean_w in POSITIVE_WORDS:
            is_neg = False
            for prev in words[max(0, i-2):i]:
                if prev.strip('.,!?\"\'') in NEGATION_WORDS:
                    is_neg = True
                    break
            if not is_neg:
                pos_words_found.append(clean_w)
                
    pos_count = len(pos_words_found)
    
    if pos_count > 0 and symptom_count == 0:
        # False Positive Mitigation: Positive sentiment with zero DSM-5 symptoms
        calibrated_prob = max(0.05, raw_prob_depressed * (0.15 ** pos_count))
        calibrated_class = "Not Depressed"
        rationale = f"Overridden by positive valence ({', '.join(pos_words_found)}) with 0 DSM-5 symptoms detected."
        is_calibrated = True
    elif symptom_count > 0:
        calibrated_prob = min(0.99, max(raw_prob_depressed, 0.50 + 0.15 * min(symptom_count, 3)))
        calibrated_class = "Depressed" if calibrated_prob >= 0.5 else "Not Depressed"
        rationale = f"Confirmed by {symptom_count} DSM-5 clinical symptom dimensions: {', '.join(active_symptoms)}."
        is_calibrated = False if abs(calibrated_prob - raw_prob_depressed) < 0.05 else True
    else:
        calibrated_prob = raw_prob_depressed
        calibrated_class = "Depressed" if calibrated_prob >= 0.5 else "Not Depressed"
        rationale = "Neutral context without overt clinical symptoms."
        is_calibrated = False
        
    return {
        "raw_prob_depressed": float(raw_prob_depressed),
        "calibrated_prob_depressed": float(round(calibrated_prob, 4)),
        "calibrated_class": calibrated_class,
        "is_calibrated": is_calibrated,
        "rationale": rationale,
        "positive_words": pos_words_found,
        "active_symptom_count": symptom_count
    }
