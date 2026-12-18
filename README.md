# Explainable Machine Learning for Depression Risk Detection from Social Media Text Using Transformer Models

**Master of Engineering (Software Engineering) Research Project**  
**Student:** Patil Priyanka Pralhad  
**Institute:** L.D. College of Engineering, Ahmedabad  
**Academic Year:** 2026–2027  

---

## 🔬 Core Novel Contributions of this Research

1. **Empirical Audit of User-Level Data Leakage in Kaggle Benchmarks:**
   - Demonstrates that naive random 80/20 train/test splits inflate accuracy by **+26.66%** because the 20,000 tweets stem from **only 72 unique users**.
   - Proves that naive models learn spurious shortcuts (e.g. pop bands like `5sos` and hockey teams like `mnwild`) rather than depression symptoms.
   - Introduces strict **User-Disjoint (StratifiedGroupKFold)** evaluation ensuring zero user overlap.

2. **Clinical Grounding Module (DSM-5 / PHQ-9 Symptom Mapping):**
   - Bridges the gap between raw machine learning attributions and psychiatric diagnosis by mapping token weights directly to 8 clinical DSM-5 dimensions: *Depressed Mood, Anhedonia, Sleep Disturbance, Fatigue, Excessive Guilt/Worthlessness, Executive Dysfunction, Anxiety, and Suicidality*.
   - Introduces the **Clinical Grounding Score** to measure whether model confidence stems from clinical symptoms or textual noise.

3. **Dual-Dataset Cross-Domain Framework:**
   - **Dataset 1:** Kaggle Twitter Dataset (`Mental-Health-Twitter.csv`) with multimodal social behavioral metadata.
   - **Dataset 2:** Official LT-EDI-ACL 2022 Depression Benchmark (`train.csv`: 6,006, `dev.csv`: 1,000, `test.csv`: 3,245 posts from independent users).

4. **Quantitative XAI Faithfulness & Adversarial Robustness Suite:**
   - Evaluates explanation faithfulness mathematically using **Comprehensiveness** (confidence drop upon top token erasure) and **Sufficiency**.
   - Stress-tests model degradation under 5 social media noise conditions: light typos, heavy typos, leetspeak, slang normalization, and hashtag masking.

---

## 📁 Repository Structure

```
ml_project_research/
├── data/
│   ├── twitter_kaggle/
│   │   └── Mental-Health-Twitter.csv          # Kaggle Twitter Dataset (20k rows, 72 users)
│   └── lt_edi_acl2022/                        # Academic Benchmark (10,251 posts)
│       ├── train.csv
│       ├── dev.csv
│       └── test.csv
├── src/
│   ├── data_loader.py                         # Data loading, cleaning, & User-Disjoint splitting
│   ├── dsm5_taxonomy.py                       # DSM-5 clinical symptom taxonomy mapping
│   ├── baselines.py                           # TF-IDF + Logistic Regression & BiLSTM
│   ├── train_transformer.py                   # Hugging Face Transformer training (GPU/MPS)
│   ├── explainability.py                      # LIME & linear attributions + DSM-5 projection
│   ├── xai_metrics.py                         # Comprehensiveness, Sufficiency, Stability
│   ├── robustness.py                          # Social media noise & typo generator
│   └── multimodal_fusion.py                   # Gated text + tabular behavioral fusion
├── experiments/
│   ├── run_leakage_audit.py                   # Experiment 1: Kaggle Leakage vs User-Disjoint
│   └── run_xai_and_robustness.py              # Experiment 2: Clinical XAI & Robustness test
├── app/
│   └── app.py                                 # Interactive Streamlit Research Dashboard
├── results/
│   ├── leakage_audit_results.json             # Empirical results from Experiment 1
│   └── xai_and_robustness_results.json        # Empirical results from Experiment 2
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run the Project

### 1. Run Experiment 1 (Data Leakage & Shortcut Audit)
```bash
PYTHONPATH=. ./.venv/bin/python experiments/run_leakage_audit.py
```

### 2. Run Experiment 2 (Explainability, DSM-5 & Robustness)
```bash
PYTHONPATH=. ./.venv/bin/python experiments/run_xai_and_robustness.py
```

### 3. Launch the Interactive Streamlit Research Dashboard
```bash
./.venv/bin/streamlit run app/app.py
```
Open your browser at `http://localhost:8501` to view the live dashboard.
