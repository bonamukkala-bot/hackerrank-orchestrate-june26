import csv
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

def load_claims(filename="claims.csv"):
    path = os.path.join(DATASET_DIR, filename)
    return pd.read_csv(path)

def load_user_history():
    path = os.path.join(DATASET_DIR, "user_history.csv")
    df = pd.read_csv(path)
    return df.set_index("user_id").to_dict(orient="index")

def load_evidence_requirements():
    path = os.path.join(DATASET_DIR, "evidence_requirements.csv")
    return pd.read_csv(path)

def get_user_history(user_id, history_dict):
    return history_dict.get(user_id, {
        "past_claim_count": 0,
        "accept_claim": 0,
        "manual_review_claim": 0,
        "rejected_claim": 0,
        "last_90_days_claim_count": 0,
        "history_flags": "none",
        "history_summary": "No history found"
    })

def get_evidence_requirements(claim_object, evidence_df):
    general = evidence_df[evidence_df["claim_object"] == "all"]
    specific = evidence_df[evidence_df["claim_object"] == claim_object]
    combined = pd.concat([general, specific])
    return combined[["applies_to", "minimum_image_evidence"]].to_dict(orient="records")