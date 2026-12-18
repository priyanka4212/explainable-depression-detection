"""
Explainable AI (XAI) for Depression Risk Detection - Research Dashboard
Author: Patil Priyanka Pralhad (L.D. College of Engineering)
Academic Year: 2026-2027
"""

import sys
import os
from pathlib import Path

# Automatically ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Set writable matplotlib cache dir
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import streamlit as st
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt

from src.data_loader import load_lt_edi_benchmark_data, load_twitter_kaggle_data
from src.baselines import TfidfLogisticBaseline
from src.explainability import DepressionExplainer
from src.dsm5_taxonomy import DSM5_SYMPTOM_DIMENSIONS
from src.robustness import perturb_text_suite
from src.xai_metrics import compute_comprehensiveness, compute_sufficiency

# Set page layout
st.set_page_config(
    page_title="Explainable ML for Depression Risk Detection",
    page_icon="🧠",
    layout="wide"
)

# Set writable matplotlib cache dir
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

@st.cache_resource
def load_trained_model():
    """Trains/caches the research baseline model on the benchmark dataset."""
    bench = load_lt_edi_benchmark_data(binary=True)
    model = TfidfLogisticBaseline(max_features=10000)
    model.fit(bench["train_df"]["clean_text"].tolist(), bench["train_df"]["binary_label"].values)
    explainer = DepressionExplainer(class_names=["Not Depressed", "Depressed"])
    return model, explainer, bench

model, explainer, bench_data = load_trained_model()

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("🧠 Navigation")
section = st.sidebar.radio(
    "Select Research Module:",
    [
        "1. Live XAI & Clinical Symptom Screening",
        "2. Kaggle Leakage & Shortcut Audit",
        "3. Adversarial Robustness Simulator",
        "4. Research Methodology & Objectives",
        "5. Public Social Media Feed & Comments"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**M.E. Research Project**\n\n"
    "**Student:** Patil Priyanka Pralhad\n\n"
    "**Institute:** L.D. College of Engineering\n\n"
    "**Dataset:** Dual-Setup (Twitter Kaggle + LT-EDI Benchmark)"
)


# ==============================================================================
# SECTION 1: LIVE XAI & CLINICAL SYMPTOM SCREENING
# ==============================================================================
if section == "1. Live XAI & Clinical Symptom Screening":
    st.title("🔬 Explainable Depression Risk Detection with Clinical Grounding")
    st.markdown(
        "This interactive dashboard demonstrates token-level model explainability and "
        "projects predictive evidence onto **DSM-5 Clinical Diagnostic Dimensions**."
    )
    
    col_input, col_preset = st.columns([3, 1])
    with col_preset:
        preset = st.selectbox(
            "Select Example Post:",
            [
                "Custom Text",
                "Case 1: Severe Anhedonia & Insomnia",
                "Case 2: Anxiety & Excessive Guilt",
                "Case 3: Healthy Control Post"
            ]
        )
    
    preset_texts = {
        "Case 1: Severe Anhedonia & Insomnia": "I feel completely numb and empty inside. Can't sleep at all and have zero energy to get out of bed. Everything feels pointless.",
        "Case 2: Anxiety & Excessive Guilt": "Severe anxiety and panic attacks keeping me up until 4am. I hate myself for being such a failure and burden to everyone.",
        "Case 3: Healthy Control Post": "Today was a productive day at the library. Finished my assignment and looking forward to the weekend trip with friends!"
    }
    
    default_text = preset_texts.get(preset, "")
    user_input = st.text_area(
        "Enter social media text to analyze:",
        value=default_text,
        height=110,
        placeholder="Type or paste social media post here..."
    )
    
    if st.button("Run Explainable Analysis", type="primary"):
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing text and projecting onto DSM-5 dimensions..."):
                explanation = explainer.explain_linear_model(user_input, model, num_features=8)
                raw_prob = explanation["prediction_probs"]["Depressed"]
                grounding_score = explanation["clinical_grounding_score"]
                calibration = explanation.get("calibration", {})
                
                calibrated_prob = calibration.get("calibrated_prob_depressed", raw_prob)
                calibrated_class = calibration.get("calibrated_class", explanation["predicted_class"])
                is_calibrated = calibration.get("is_calibrated", False)
                rationale = calibration.get("rationale", "")
                
                # Clinical Decision Banner
                if is_calibrated:
                    st.info(f"💡 **Clinical Evidence Calibration Active:** {rationale}")
                
                # Top metrics row
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    if calibrated_class == "Depressed":
                        st.metric("Clinical Decision", "Depression Risk Detected ⚠️", delta=f"{calibrated_prob:.1%} Risk", delta_color="inverse")
                    else:
                        st.metric("Clinical Decision", "No Elevated Risk ✅", delta=f"{(1-calibrated_prob):.1%} Healthy Conf")
                        
                with col2:
                    st.metric("Calibrated Risk Probability", f"{calibrated_prob:.1%}")
                    st.progress(calibrated_prob)
                    
                with col3:
                    st.metric("Raw ML Baseline Score", f"{raw_prob:.1%}")
                    st.caption("Standard ungrounded model (susceptible to dataset bias)")
                    
                with col4:
                    st.metric(
                        "Clinical Grounding Score",
                        f"{grounding_score:.1%}",
                        help="Proportion of top predictive weights mapping directly to DSM-5 symptoms vs superficial words."
                    )
                    st.caption(f"{calibration.get('active_symptom_count', 0)} DSM-5 symptoms matched")

                st.markdown("---")
                
                # Visualizations
                col_xai, col_dsm = st.columns([1, 1])
                
                with col_xai:
                    st.subheader("🔍 Token-Level Attributions")
                    st.caption("Tokens pushing toward depression risk (positive) vs control (negative):")
                    
                    tokens_df = pd.DataFrame(
                        explanation["token_attributions"],
                        columns=["Token / N-gram", "Attribution Weight"]
                    )
                    
                    fig, ax = plt.subplots(figsize=(6, 4))
                    colors = ["#e74c3c" if w > 0 else "#2ecc71" for w in tokens_df["Attribution Weight"]]
                    ax.barh(tokens_df["Token / N-gram"], tokens_df["Attribution Weight"], color=colors)
                    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
                    ax.set_xlabel("Linear Model Weight")
                    ax.invert_yaxis()
                    st.pyplot(fig)
                    
                with col_dsm:
                    st.subheader("📋 DSM-5 Symptom Dimensions")
                    st.caption("Projected intensity across recognized psychiatric criteria:")
                    
                    profile = explanation["dsm5_symptom_profile"]
                    dsm_data = [
                        {"Dimension": dim, "Intensity (%)": details["percentage_intensity"]}
                        for dim, details in profile.items()
                        if details["percentage_intensity"] > 0
                    ]
                    
                    if dsm_data:
                        dsm_df = pd.DataFrame(dsm_data)
                        fig2, ax2 = plt.subplots(figsize=(6, 4))
                        ax2.barh(dsm_df["Dimension"], dsm_df["Intensity (%)"], color="#3498db")
                        ax2.set_xlim(0, 100)
                        ax2.set_xlabel("Symptom Share (%)")
                        ax2.invert_yaxis()
                        st.pyplot(fig2)
                        
                        st.markdown("**Identified Clinical Drivers:**")
                        for row in dsm_data:
                            dim = row["Dimension"]
                            tokens = [f"**{t}**" for t, _ in profile[dim]["top_contributing_tokens"]]
                            st.write(f"• **{dim}**: Driven by {', '.join(tokens)}")
                    else:
                        st.info("No tokens directly mapped to the primary DSM-5 symptom lexicon.")


# ==============================================================================
# SECTION 2: KAGGLE LEAKAGE & SHORTCUT AUDIT
# ==============================================================================
elif section == "2. Kaggle Leakage & Shortcut Audit":
    st.title("🚨 Empirical Finding: The Kaggle Data Leakage Trap")
    st.markdown(
        "Standard Kaggle notebooks evaluate `Mental-Health-Twitter.csv` using naive 80/20 random splits. "
        "Because **only 72 unique users** exist across 20,000 tweets, models memorize specific users' "
        "fandom hashtags and vocabulary rather than depression signals."
    )
    
    # Load experiment 1 results
    results_path = "results/leakage_audit_results.json"
    if os.path.exists(results_path):
        with open(results_path) as f:
            res = json.load(f)
            
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Naive Random Split Acc", f"{res['random_split_test_metrics']['accuracy']:.2%}")
            st.caption("63 / 72 users overlap across Train & Test")
            
        with col2:
            st.metric("User-Disjoint Split Acc", f"{res['user_disjoint_test_metrics']['accuracy']:.2%}")
            st.caption("0 overlapping users (Evaluated on Unseen Users)")
            
        with col3:
            drop = res["inflation_delta"]["accuracy_inflation"] * 100
            st.metric("Data Leakage Drop", f"-{drop:.2f}%", delta_color="inverse")
            st.caption("Real-world generalization collapse")

        st.markdown("---")
        st.subheader("🔎 Shortcut Vocabulary Learned by Naive Model")
        st.write("Notice how the naive model learned pop bands and hockey teams instead of depression:")
        
        col_dep, col_ctrl = st.columns(2)
        with col_dep:
            st.markdown("**Top 'Depression' Indicators Learned:**")
            dep_tokens = res["top_features"]["random_split"]["depressed_indicators"][:8]
            st.table(pd.DataFrame(dep_tokens, columns=["Token", "Coefficient"]))
            st.caption("Includes: 5sos (pop band), mnwild (hockey team), bbmas (music awards)")
            
        with col_ctrl:
            st.markdown("**Top 'Control' Indicators Learned:**")
            ctrl_tokens = res["top_features"]["random_split"]["control_indicators"][:8]
            st.table(pd.DataFrame(ctrl_tokens, columns=["Token", "Coefficient"]))
            st.caption("Includes: celebrity fan voting hashtags (#yongkissreturnonpbb)")
    else:
        st.warning("Please run experiments/run_leakage_audit.py to populate results.")


# ==============================================================================
# SECTION 3: ADVERSARIAL ROBUSTNESS SIMULATOR
# ==============================================================================
elif section == "3. Adversarial Robustness Simulator":
    st.title("🛡️ Adversarial Robustness & Noise Stress-Testing")
    st.markdown(
        "Social media text is filled with slang, typos, and leetspeak. "
        "Test how model predictions and explanation rankings degrade under controlled perturbations."
    )
    
    sample_text = st.text_area(
        "Original Social Media Text:",
        value="I feel completely exhausted and depressed. Can't sleep at all tonight and have zero motivation.",
        height=90
    )
    
    if st.button("Generate Perturbations & Test Stability", type="primary"):
        perturbations = perturb_text_suite(sample_text, seed=42)
        
        orig_exp = explainer.explain_linear_model(sample_text, model, num_features=5)
        orig_prob = orig_exp["prediction_probs"]["Depressed"]
        
        results_rows = []
        for p_name, p_text in perturbations.items():
            p_exp = explainer.explain_linear_model(p_text, model, num_features=5)
            p_prob = p_exp["prediction_probs"]["Depressed"]
            
            orig_tokens = [w for w, _ in orig_exp["token_attributions"]]
            p_tokens = [w for w, _ in p_exp["token_attributions"]]
            
            inter = len(set(orig_tokens).intersection(set(p_tokens)))
            union = len(set(orig_tokens).union(set(p_tokens)))
            stab = inter / union if union > 0 else 1.0
            
            results_rows.append({
                "Perturbation Type": p_name,
                "Perturbed Text": p_text,
                "Depressed Probability": f"{p_prob:.2%}",
                "Probability Shift": f"{(p_prob - orig_prob):+.2%}",
                "Explanation Jaccard Stability": f"{stab:.2f}"
            })
            
        st.dataframe(pd.DataFrame(results_rows), use_container_width=True)


# ==============================================================================
# SECTION 4: RESEARCH METHODOLOGY & OBJECTIVES
# ==============================================================================
elif section == "4. Research Methodology & Objectives":
    st.title("📖 M.E. Research Proposal Alignment & Novel Contributions")
    st.markdown(
        """
        ### Research Overview
        * **Title:** Explainable Machine Learning for Depression Risk Detection from Social Media Text Using Transformer Models
        * **Student:** Patil Priyanka Pralhad (M.E. Computer Engineering, L.D. College of Engineering)
        
        ### 4 Core Novel Research Contributions:
        1. **Rigorous Leakage & Shortcut Audit:** Proving that naive Kaggle random splits inflate accuracy by +26.66% through user memorization, establishing strict User-Disjoint (GroupKFold) benchmarking.
        2. **Clinical Grounding (DSM-5 Taxonomy):** Transforming uninterpreted token attribution weights into actionable psychiatric symptom dimensions (Depressed Mood, Anhedonia, Sleep, Fatigue, Worthlessness, Anxiety, Suicidality).
        3. **Dual-Dataset Benchmark:** Evaluating models across both Twitter Kaggle (with multimodal behavioral metadata) and the official LT-EDI-ACL 2022 depression corpus (10,251 posts).
        4. **Quantitative XAI Faithfulness & Robustness:** Evaluating explanations mathematically via Comprehensiveness, Sufficiency, and Jaccard Stability under social media noise.
        """
    )


# ==============================================================================
# SECTION 5: PUBLIC SOCIAL MEDIA FEED & COMMENTS CLASSIFIER
# ==============================================================================
elif section == "5. Public Social Media Feed & Comments":
    st.title("📱 Public Social Media Feed & Comments Classifier")
    st.markdown(
        "Simulates viewing a **public social media post and its comment thread** (like browsing public Facebook/Reddit posts "
        "without logging in) and automatically classifies both the post and every comment as **Depression Risk** vs **Non-Depression**, "
        "complete with DSM-5 clinical grounding."
    )

    PUBLIC_THREADS = {
        "Thread 1: Public Mental Health Support Post (Mixed Comments)": {
            "author": "@rahul_dev_24",
            "time": "2 hrs ago • Public Post",
            "post": "Honestly been struggling to keep up with work lately. Everything feels exhausting and I can't sleep before 4am.",
            "comments": [
                {"author": "@neha_k", "time": "1 hr ago", "text": "Same here, I feel completely numb and pointless every single morning. Zero energy to even get out of bed."},
                {"author": "@amit_patel", "time": "55 mins ago", "text": "Stay strong bro! Take a short break this weekend, we are all here for you."},
                {"author": "@priya_s", "time": "40 mins ago", "text": "I hate myself for being such a failure and burden to my family lately. Anxiety keeps me awake all night."},
                {"author": "@rohan_99", "time": "30 mins ago", "text": "i am very happy to hear you are reaching out! Let's grab coffee tomorrow and talk."},
                {"author": "@kavya_m", "time": "20 mins ago", "text": "Just finished my college project presentation today, feeling relieved and excited for the holidays!"},
                {"author": "@anonymous_77", "time": "10 mins ago", "text": "My brain fog is so heavy, I can't focus on anything and feel completely drained."}
            ]
        },
        "Thread 2: University Exam Season Discussion": {
            "author": "@campus_updates",
            "time": "4 hrs ago • Public Post",
            "post": "Final semester submissions are next week! How is everyone holding up?",
            "comments": [
                {"author": "@student_01", "time": "3 hrs ago", "text": "Super stressed about tomorrow's exam, doing last-minute revision with friends. We can do this!"},
                {"author": "@student_02", "time": "2 hrs ago", "text": "I feel hopeless and worthless, crying every night because nothing seems to work anymore."},
                {"author": "@student_03", "time": "1 hr ago", "text": "Today was a productive day at the library. Finished my assignment and looking forward to the weekend trip!"},
                {"author": "@student_04", "time": "35 mins ago", "text": "Severe panic attacks and insomnia keeping me up till 4am, I feel completely alone."}
            ]
        },
        "Custom Thread: Paste Your Own Post & Comments": {
            "author": "@public_user",
            "time": "Just now • Public Post",
            "post": "",
            "comments": []
        }
    }

    selected_thread = st.selectbox("Select Public Feed Scenario:", list(PUBLIC_THREADS.keys()))
    thread_data = PUBLIC_THREADS[selected_thread]

    if "custom_thread_comments" not in st.session_state:
        st.session_state.custom_thread_comments = {}

    if selected_thread == "Custom Thread: Paste Your Own Post & Comments":
        post_text = st.text_area(
            "Public Post Text:",
            value="Feeling overwhelmed this week, wondering how everyone else is coping.",
            height=80
        )
        raw_comments = st.text_area(
            "Public Comments (one comment per line):",
            value="I feel completely empty and hopeless, can't sleep at all.\nHad a wonderful morning walk and feeling very happy today!\nEverything feels pointless and I have zero energy.",
            height=130
        )
        comments_list = [
            {"author": f"@commenter_{i+1}", "time": f"{(i+1)*5} mins ago", "text": line.strip()}
            for i, line in enumerate(raw_comments.splitlines())
            if line.strip()
        ]
        post_author = "@public_user"
        post_time = "Just now • Public Post"
    else:
        post_author = thread_data["author"]
        post_time = thread_data["time"]
        post_text = thread_data["post"]
        extra = st.session_state.custom_thread_comments.get(selected_thread, [])
        comments_list = thread_data["comments"] + extra

        with st.form(key=f"add_comment_{selected_thread}", clear_on_submit=True):
            col_c1, col_c2 = st.columns([4, 1])
            with col_c1:
                new_comment = st.text_input("Write a public comment to test live classification:", placeholder="Type a comment (e.g., 'I feel so lonely and hopeless' or 'Feeling very happy today!')")
            with col_c2:
                submitted = st.form_submit_button("Post Comment")
            if submitted and new_comment.strip():
                st.session_state.custom_thread_comments.setdefault(selected_thread, []).append(
                    {"author": "@guest_viewer", "time": "Just now", "text": new_comment.strip()}
                )
                st.rerun()

    def classify_item(text: str):
        exp = explainer.explain_linear_model(text, model, num_features=5)
        raw_p = exp["prediction_probs"]["Depressed"]
        cal = exp.get("calibration", {})
        cal_p = cal.get("calibrated_prob_depressed", raw_p)
        cal_cls = cal.get("calibrated_class", exp["predicted_class"])
        cgs = exp["clinical_grounding_score"]
        active_syms = [
            dim for dim, info in exp["dsm5_symptom_profile"].items()
            if info["percentage_intensity"] > 0
        ]
        top_pos_tokens = [w for w, wt in exp["token_attributions"] if wt > 0][:3]
        return {
            "class": cal_cls,
            "prob": cal_p,
            "raw_prob": raw_p,
            "cgs": cgs,
            "symptoms": active_syms,
            "tokens": top_pos_tokens,
            "rationale": cal.get("rationale", "")
        }

    # Classify main post + all comments
    post_res = classify_item(post_text)
    comment_results = [(c, classify_item(c["text"])) for c in comments_list]

    all_res = [post_res] + [r for _, r in comment_results]
    flagged_count = sum(1 for r in all_res if r["class"] == "Depressed")
    healthy_count = len(all_res) - flagged_count

    symptom_counts = {}
    for r in all_res:
        for s in r["symptoms"]:
            symptom_counts[s] = symptom_counts.get(s, 0) + 1
    dominant_symptom = max(symptom_counts, key=symptom_counts.get) if symptom_counts else "None Detected"

    # Thread Summary Metrics
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Items Analyzed", f"{len(all_res)} (1 Post + {len(comment_results)} Comments)")
    m2.metric("Depression Risk Flagged", f"{flagged_count} ({flagged_count/max(1,len(all_res)):.0%})")
    m3.metric("Non-Depression / Healthy", f"{healthy_count} ({healthy_count/max(1,len(all_res)):.0%})")
    m4.metric("Dominant DSM-5 Symptom", dominant_symptom)

    st.markdown("---")
    st.subheader("Public Post & Comment Thread")

    # Render Main Post Card
    with st.container(border=True):
        p_col1, p_col2 = st.columns([3, 1])
        with p_col1:
            st.markdown(f"**{post_author}** · `{post_time}`")
            st.write(post_text)
        with p_col2:
            if post_res["class"] == "Depressed":
                st.error(f"⚠️ **Depression Risk**\n\nRisk: **{post_res['prob']:.1%}** | CGS: **{post_res['cgs']:.1%}**")
            else:
                st.success(f"✅ **Non-Depression**\n\nRisk: **{post_res['prob']:.1%}** | CGS: **{post_res['cgs']:.1%}**")
        if post_res["symptoms"]:
            st.caption(f"DSM-5 Symptoms: {', '.join(post_res['symptoms'])} | Key tokens: {', '.join(post_res['tokens'])}")

    # Render Comments Indented
    summary_rows = [{
        "Item": "Main Post",
        "Author": post_author,
        "Text": post_text,
        "Prediction": post_res["class"],
        "Calibrated Risk": f"{post_res['prob']:.1%}",
        "CGS": f"{post_res['cgs']:.1%}",
        "DSM-5 Symptoms": ", ".join(post_res["symptoms"]) if post_res["symptoms"] else "None"
    }]

    for idx, (c, res) in enumerate(comment_results, start=1):
        _, c_card = st.columns([0.06, 0.94])
        with c_card:
            with st.container(border=True):
                cc1, cc2 = st.columns([3, 1])
                with cc1:
                    st.markdown(f"**{c['author']}** · `{c['time']}`")
                    st.write(c["text"])
                with cc2:
                    if res["class"] == "Depressed":
                        st.error(f"⚠️ **Depression Risk**\n\nRisk: **{res['prob']:.1%}** | CGS: **{res['cgs']:.1%}**")
                    else:
                        st.success(f"✅ **Non-Depression**\n\nRisk: **{res['prob']:.1%}** | CGS: **{res['cgs']:.1%}**")
                details = []
                if res["symptoms"]:
                    details.append(f"DSM-5: {', '.join(res['symptoms'])}")
                if res["tokens"]:
                    details.append(f"Drivers: {', '.join(res['tokens'])}")
                if res["rationale"]:
                    details.append(res["rationale"])
                if details:
                    st.caption(" | ".join(details))

        summary_rows.append({
            "Item": f"Comment {idx}",
            "Author": c["author"],
            "Text": c["text"],
            "Prediction": res["class"],
            "Calibrated Risk": f"{res['prob']:.1%}",
            "CGS": f"{res['cgs']:.1%}",
            "DSM-5 Symptoms": ", ".join(res["symptoms"]) if res["symptoms"] else "None"
        })

    st.markdown("---")
    st.subheader("📊 Thread Classification Summary Table")
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True)
    st.download_button(
        label="Download Thread Classification CSV",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="public_thread_classification.csv",
        mime="text/csv"
    )
