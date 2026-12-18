"""
Experiment 1: User-Level Data Leakage & Shortcut Learning Audit.
Directly quantifies:
1. Standard Random Row Split (Naive Kaggle protocol)
2. Strict User-Disjoint Split (Methodologically sound protocol)
3. Cross-Dataset Generalization onto the LT-EDI-ACL 2022 Benchmark
"""

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import numpy as np
import pandas as pd
from src.data_loader import load_twitter_kaggle_data, load_lt_edi_benchmark_data
from src.baselines import TfidfLogisticBaseline, compute_classification_metrics
from src.explainability import DepressionExplainer
from src.dsm5_taxonomy import compute_clinical_grounding_score


def run_experiment():
    print("=" * 70)
    print("EXPERIMENT 1: DATA LEAKAGE & GENERALIZATION AUDIT")
    print("=" * 70)
    
    os.makedirs("results", exist_ok=True)
    
    # --- 1. Naive Kaggle Random Split ---
    print("\n[1/3] Benchmarking Naive Kaggle Random Split (Leakage Vulnerable)...")
    data_random = load_twitter_kaggle_data(split_strategy="random", test_size=0.2, random_state=42)
    model_random = TfidfLogisticBaseline()
    model_random.fit(data_random["train_df"]["clean_text"].tolist(), data_random["train_df"]["label"].values)
    
    metrics_random_test = model_random.evaluate(
        data_random["test_df"]["clean_text"].tolist(),
        data_random["test_df"]["label"].values
    )
    print(f"  Random Split Test Accuracy: {metrics_random_test['accuracy']:.4f}")
    print(f"  Random Split Test Macro F1: {metrics_random_test['f1_macro']:.4f}")
    print(f"  Random Split Depressed F1: {metrics_random_test['f1_depressed']:.4f}")
    print(f"  Overlapping Users between Train & Test: {data_random['leakage_info']['overlapping_users_count']} / {data_random['leakage_info']['total_users']}")

    # --- 2. Strict User-Disjoint Split ---
    print("\n[2/3] Benchmarking Strict User-Disjoint Split (Leakage Free)...")
    data_disjoint = load_twitter_kaggle_data(split_strategy="user_disjoint", test_size=0.2, random_state=42)
    model_disjoint = TfidfLogisticBaseline()
    model_disjoint.fit(data_disjoint["train_df"]["clean_text"].tolist(), data_disjoint["train_df"]["label"].values)
    
    metrics_disjoint_test = model_disjoint.evaluate(
        data_disjoint["test_df"]["clean_text"].tolist(),
        data_disjoint["test_df"]["label"].values
    )
    print(f"  User-Disjoint Test Accuracy: {metrics_disjoint_test['accuracy']:.4f}")
    print(f"  User-Disjoint Test Macro F1: {metrics_disjoint_test['f1_macro']:.4f}")
    print(f"  User-Disjoint Depressed F1: {metrics_disjoint_test['f1_depressed']:.4f}")
    print(f"  Overlapping Users: {data_disjoint['leakage_info']['overlapping_users_count']} (Zero Leakage!)")
    
    # Calculate performance delta
    delta_acc = metrics_random_test['accuracy'] - metrics_disjoint_test['accuracy']
    delta_f1 = metrics_random_test['f1_macro'] - metrics_disjoint_test['f1_macro']
    print(f"\n  🚨 INFLATION PENALTY (Leakage Effect):")
    print(f"  Accuracy drop on unseen users: -{delta_acc * 100:.2f}%")
    print(f"  Macro-F1 drop on unseen users: -{delta_f1 * 100:.2f}%")

    # --- 3. Cross-Dataset Generalization on LT-EDI Benchmark ---
    print("\n[3/3] Testing Cross-Dataset Generalization on LT-EDI Benchmark...")
    benchmark_data = load_lt_edi_benchmark_data(binary=True)
    bench_test_df = benchmark_data["test_df"]
    
    # Evaluate model trained on Twitter Kaggle against LT-EDI
    bench_metrics_random = model_random.evaluate(bench_test_df["clean_text"].tolist(), bench_test_df["binary_label"].values)
    bench_metrics_disjoint = model_disjoint.evaluate(bench_test_df["clean_text"].tolist(), bench_test_df["binary_label"].values)
    
    print(f"  Cross-Dataset (Model Random on LT-EDI) Macro F1: {bench_metrics_random['f1_macro']:.4f}")
    print(f"  Cross-Dataset (Model Disjoint on LT-EDI) Macro F1: {bench_metrics_disjoint['f1_macro']:.4f}")
    
    # Train directly on LT-EDI for comparison
    model_lt_edi = TfidfLogisticBaseline()
    model_lt_edi.fit(benchmark_data["train_df"]["clean_text"].tolist(), benchmark_data["train_df"]["binary_label"].values)
    lt_edi_in_domain_metrics = model_lt_edi.evaluate(bench_test_df["clean_text"].tolist(), bench_test_df["binary_label"].values)
    print(f"  In-Domain LT-EDI Trained Model Macro F1: {lt_edi_in_domain_metrics['f1_macro']:.4f}")

    # --- 4. Vocabulary Shortcut Analysis ---
    top_random_features = model_random.get_top_features(top_k=15)
    top_disjoint_features = model_disjoint.get_top_features(top_k=15)
    
    results = {
        "random_split_test_metrics": metrics_random_test,
        "user_disjoint_test_metrics": metrics_disjoint_test,
        "inflation_delta": {
            "accuracy_inflation": float(round(delta_acc, 4)),
            "macro_f1_inflation": float(round(delta_f1, 4))
        },
        "cross_dataset_metrics": {
            "model_random_on_lt_edi": bench_metrics_random,
            "model_disjoint_on_lt_edi": bench_metrics_disjoint,
            "in_domain_lt_edi": lt_edi_in_domain_metrics
        },
        "top_features": {
            "random_split": top_random_features,
            "user_disjoint": top_disjoint_features
        }
    }
    
    out_path = "results/leakage_audit_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Full experiment results saved to {out_path}")


if __name__ == "__main__":
    run_experiment()
