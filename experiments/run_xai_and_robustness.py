"""
Experiment 2: Explainability, Clinical DSM-5 Grounding, and Robustness Stress-Testing.
Evaluates:
1. LIME & Linear Attributions
2. Projection into 8 DSM-5 Clinical Dimensions
3. Quantitative Faithfulness (Comprehensiveness & Sufficiency)
4. Adversarial Noise Robustness & Explanation Stability
"""

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import numpy as np
from src.data_loader import load_lt_edi_benchmark_data, load_twitter_kaggle_data
from src.baselines import TfidfLogisticBaseline
from src.explainability import DepressionExplainer
from src.xai_metrics import compute_comprehensiveness, compute_sufficiency, compute_explanation_stability
from src.robustness import perturb_text_suite


def run_experiment():
    print("=" * 70)
    print("EXPERIMENT 2: EXPLAINABILITY, DSM-5 GROUNDING & ROBUSTNESS")
    print("=" * 70)
    
    os.makedirs("results", exist_ok=True)
    
    # Train robust baseline on LT-EDI Benchmark (unbiased clinical texts)
    print("\n[1/4] Training Baseline Model on Benchmark Data...")
    bench_data = load_lt_edi_benchmark_data(binary=True)
    train_texts = bench_data["train_df"]["clean_text"].tolist()
    train_labels = bench_data["train_df"]["binary_label"].values
    test_texts = bench_data["test_df"]["clean_text"].tolist()
    test_labels = bench_data["test_df"]["binary_label"].values
    
    model = TfidfLogisticBaseline()
    model.fit(train_texts, train_labels)
    
    explainer = DepressionExplainer(class_names=["Not Depressed", "Depressed"])
    
    # Sample real clinical test cases
    sample_cases = [
        "I feel completely numb and empty inside. Can't sleep at all and have zero energy to get out of bed. Everything feels pointless.",
        "Today was a productive day at the library. Finished my assignment and looking forward to the weekend trip with friends!",
        "Severe anxiety and panic attacks keeping me up until 4am. I hate myself for being such a failure and burden to everyone."
    ]
    
    # --- 2. Explainability & DSM-5 Symptom Attribution ---
    print("\n[2/4] Generating Explanations & Projecting onto Clinical DSM-5 Taxonomy...")
    case_studies = []
    
    for i, text in enumerate(sample_cases):
        exp_res = explainer.explain_linear_model(text, model, num_features=8)
        top_tokens = [w for w, _ in exp_res["token_attributions"]]
        
        # Compute faithfulness
        comp = compute_comprehensiveness(text, top_tokens, model.predict_proba)
        suff = compute_sufficiency(text, top_tokens, model.predict_proba)
        
        # Get active DSM-5 dimensions
        active_dims = {
            dim: val for dim, val in exp_res["dsm5_symptom_profile"].items()
            if val["percentage_intensity"] > 0
        }
        
        case_info = {
            "case_id": i + 1,
            "text": text,
            "predicted_class": exp_res["predicted_class"],
            "depressed_probability": exp_res["prediction_probs"]["Depressed"],
            "top_tokens": exp_res["token_attributions"],
            "clinical_grounding_score": exp_res["clinical_grounding_score"],
            "faithfulness": {
                "comprehensiveness": comp,
                "sufficiency": suff
            },
            "active_dsm5_symptoms": active_dims
        }
        case_studies.append(case_info)
        
        print(f"\n  --- Case {i+1} ---")
        print(f"  Text: \"{text[:80]}...\"")
        print(f"  Prediction: {case_info['predicted_class']} (Prob: {case_info['depressed_probability']:.2%})")
        print(f"  Top Attributions: {[f'{w} ({s:.2f})' for w, s in exp_res['token_attributions'][:4]]}")
        print(f"  Clinical Grounding Score: {case_info['clinical_grounding_score']:.2%}")
        print(f"  Faithfulness: Comp={comp:.4f}, Suff={suff:.4f}")
        print("  Active DSM-5 Dimensions:")
        for dim, details in active_dims.items():
            print(f"    • {dim}: {details['percentage_intensity']:.1f}% intensity (Tokens: {details['top_contributing_tokens']})")

    # --- 3. Robustness Stress-Testing ---
    print("\n[3/4] Robustness Evaluation Under Adversarial & Social Media Perturbations...")
    # Test on a cohort of 500 benchmark test instances
    eval_cohort = test_texts[:500]
    eval_labels = test_labels[:500]
    
    # Baseline performance on clean cohort
    baseline_metrics = model.evaluate(eval_cohort, eval_labels)
    print(f"  Clean Benchmark Macro F1: {baseline_metrics['f1_macro']:.4f}")
    
    robustness_results = {"clean": baseline_metrics}
    perturbation_types = ["typos_light", "typos_heavy", "leetspeak", "slang_normalized", "hashtags_stripped"]
    
    for p_type in perturbation_types:
        perturbed_cohort = [perturb_text_suite(t, seed=42)[p_type] for t in eval_cohort]
        p_metrics = model.evaluate(perturbed_cohort, eval_labels)
        delta_f1 = baseline_metrics["f1_macro"] - p_metrics["f1_macro"]
        
        robustness_results[p_type] = {
            "metrics": p_metrics,
            "f1_drop": float(round(delta_f1, 4))
        }
        print(f"  Perturbation [{p_type}]: Macro F1 = {p_metrics['f1_macro']:.4f} (Drop: -{delta_f1 * 100:.2f}%)")

    # --- 4. Explanation Stability Audit ---
    print("\n[4/4] Auditing Explanation Stability Under Perturbations...")
    stability_scores = []
    for text in sample_cases[:2]:
        orig_exp = explainer.explain_linear_model(text, model, num_features=5)
        orig_top = [w for w, _ in orig_exp["token_attributions"]]
        
        perturbed_variants = perturb_text_suite(text, seed=42)
        for p_name, p_text in perturbed_variants.items():
            if p_name == "original":
                continue
            p_exp = explainer.explain_linear_model(p_text, model, num_features=5)
            p_top = [w for w, _ in p_exp["token_attributions"]]
            stab = compute_explanation_stability(orig_top, p_top)
            stability_scores.append({"text_snippet": text[:40], "perturbation": p_name, "jaccard_stability": stab})
            
    final_output = {
        "case_studies": case_studies,
        "robustness_benchmark": robustness_results,
        "explanation_stability": stability_scores
    }
    
    out_path = "results/xai_and_robustness_results.json"
    with open(out_path, "w") as f:
        json.dump(final_output, f, indent=2)
    print(f"\n[DONE] Results successfully saved to {out_path}")


if __name__ == "__main__":
    run_experiment()
