"""
Data Loader & Preprocessing Pipeline for Dual-Dataset Research:
1. Twitter Kaggle Dataset (Mental-Health-Twitter.csv)
2. LT-EDI-ACL2022 Academic Benchmark Dataset (train, dev, test)

Supports both:
- Standard random train/test split (to reproduce Kaggle baseline & quantify data leakage)
- User-Disjoint GroupKFold split (to prevent user-identity shortcut learning)
"""

import os
import re
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from sklearn.model_selection import train_test_split, GroupKFold, StratifiedGroupKFold


def clean_social_text(text: str, mask_mentions: bool = True, mask_urls: bool = True) -> str:
    """
    Cleans informal social media text while preserving affective markers.
    """
    if not isinstance(text, str):
        return ""
    
    # Normalize line breaks and tabs
    text = re.sub(r'[\r\n\t]+', ' ', text)
    
    # Mask URLs
    if mask_urls:
        text = re.sub(r'https?://\S+|www\.\S+', '[URL]', text)
        
    # Mask user mentions
    if mask_mentions:
        text = re.sub(r'@\w+', '[USER]', text)
        
    # Normalize excessive character repetition (e.g. 'soooo' -> 'soo')
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    # Clean redundant whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_twitter_kaggle_data(
    filepath: str = "data/twitter_kaggle/Mental-Health-Twitter.csv",
    split_strategy: str = "user_disjoint",
    test_size: float = 0.2,
    random_state: int = 42
) -> Dict:
    """
    Loads and splits the Twitter Kaggle dataset.
    
    Args:
        filepath: Path to Mental-Health-Twitter.csv.
        split_strategy: 'random' (naive row split) or 'user_disjoint' (GroupKFold by user_id).
        test_size: Proportion of test data.
        random_state: Random seed.
        
    Returns:
        Dict with 'train', 'test', metadata features, and split statistics.
    """
    if not os.path.exists(filepath):
        # Fallback to current folder if not moved yet
        if os.path.exists("Mental-Health-Twitter.csv"):
            filepath = "Mental-Health-Twitter.csv"
        else:
            raise FileNotFoundError(f"File not found: {filepath}")
            
    df = pd.read_csv(filepath)
    df["clean_text"] = df["post_text"].apply(clean_social_text)
    
    # Extract behavioral tabular features from metadata
    df["log_followers"] = np.log1p(df["followers"].clip(lower=0))
    df["log_friends"] = np.log1p(df["friends"].clip(lower=0))
    df["log_statuses"] = np.log1p(df["statuses"].clip(lower=0))
    df["log_favourites"] = np.log1p(df["favourites"].clip(lower=0))
    df["retweet_count"] = df["retweets"].clip(lower=0)
    df["follower_to_friend_ratio"] = df["followers"] / (df["friends"] + 1)
    
    # Parse timestamp
    df["post_created_dt"] = pd.to_datetime(df["post_created"], errors="coerce")
    df["post_hour"] = df["post_created_dt"].dt.hour.fillna(12).astype(int)
    # Night-posting indicator (11 PM to 5 AM)
    df["is_night_post"] = ((df["post_hour"] >= 23) | (df["post_hour"] <= 5)).astype(int)
    
    feature_cols = [
        "log_followers", "log_friends", "log_statuses",
        "log_favourites", "retweet_count", "follower_to_friend_ratio",
        "post_hour", "is_night_post"
    ]
    
    if split_strategy == "random":
        # Naive split (replicates Kaggle data leakage)
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df["label"]
        )
        overlap_users = len(set(train_df["user_id"]).intersection(set(test_df["user_id"])))
        leakage_info = {
            "strategy": "random_row_split",
            "overlapping_users_count": overlap_users,
            "total_users": df["user_id"].nunique(),
            "leakage_warning": True
        }
    elif split_strategy == "user_disjoint":
        # Strict user-disjoint split (StratifiedGroupKFold)
        sgkf = StratifiedGroupKFold(n_splits=int(1 / test_size), shuffle=True, random_state=random_state)
        train_idx, test_idx = next(sgkf.split(df, df["label"], df["user_id"]))
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        
        overlap_users = len(set(train_df["user_id"]).intersection(set(test_df["user_id"])))
        leakage_info = {
            "strategy": "user_disjoint_group_kfold",
            "overlapping_users_count": overlap_users,
            "train_users": train_df["user_id"].nunique(),
            "test_users": test_df["user_id"].nunique(),
            "leakage_warning": False
        }
    else:
        raise ValueError(f"Unknown split_strategy: {split_strategy}")
        
    return {
        "train_df": train_df.reset_index(drop=True),
        "test_df": test_df.reset_index(drop=True),
        "feature_cols": feature_cols,
        "leakage_info": leakage_info,
        "total_records": len(df)
    }


def load_lt_edi_benchmark_data(
    data_dir: str = "data/lt_edi_acl2022",
    binary: bool = True
) -> Dict:
    """
    Loads the official LT-EDI-ACL 2022 depression benchmark dataset.
    
    Labels:
    - 0: not depression
    - 1: moderate depression
    - 2: severe depression
    
    If binary=True:
    - 0: Not depressed (0)
    - 1: Depressed (1 or 2)
    """
    splits = {}
    for split_name in ["train", "dev", "test"]:
        path = os.path.join(data_dir, f"{split_name}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}")
        df = pd.read_csv(path)
        df["clean_text"] = df["text"].apply(clean_social_text)
        
        if binary:
            # In official LT-EDI dataset: 0 = 'severe', 1 = 'moderate', 2 = 'not depression'
            # Therefore: 0 and 1 are Depressed (1), and 2 is Not Depressed (0)
            df["binary_label"] = (df["labels"] != 2).astype(int)
        splits[split_name] = df
        
    return {
        "train_df": splits["train"].reset_index(drop=True),
        "dev_df": splits["dev"].reset_index(drop=True),
        "test_df": splits["test"].reset_index(drop=True),
        "is_binary": binary,
        "class_mapping": {0: "severe depression", 1: "moderate depression", 2: "not depression"}
    }
