import os
import sys
import pandas as pd
import argparse
import time

# Ensure imports work from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.csv_utils import load_user_history, load_evidence_requirements, get_user_history, get_evidence_requirements
from utils.image_utils import prepare_images
from agent.claim_parser import parse_claim
from agent.vision_analyzer import analyze_images
from agent.risk_evaluator import evaluate_risk
from agent.evidence_checker import check_evidence
from agent.verdict_synthesizer import synthesize_verdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Correctly pointing to the dataset folder in the root directory
DATASET_DIR = os.path.join(os.path.dirname(BASE_DIR), "dataset")

def process_claim(row, user_history_dict, evidence_df):
    try:
        user_id = row["user_id"]
        image_paths_str = row["image_paths"]
        user_claim = row["user_claim"]
        claim_object = row["claim_object"]

        claim_parsed = parse_claim(user_claim, claim_object)
        images = prepare_images(image_paths_str)

        if not images:
            return build_fallback_row(row)

        vision_result = analyze_images(images, claim_object, claim_parsed.get("claimed_damage", ""), claim_parsed.get("claimed_part", ""))
        user_hist = get_user_history(user_id, user_history_dict)
        risk_flags = evaluate_risk(user_hist, claim_parsed, vision_result)
        evidence_result = check_evidence(claim_object, vision_result, get_evidence_requirements(claim_object, evidence_df), claim_parsed.get("claimed_part", "unknown"))

        verdict = synthesize_verdict(claim_object, claim_parsed, vision_result, evidence_result, risk_flags, user_hist)

        return {
            "user_id": user_id, "image_paths": image_paths_str, "user_claim": user_claim,
            "claim_object": claim_object, "evidence_standard_met": str(evidence_result["evidence_standard_met"]).lower(),
            "evidence_standard_met_reason": evidence_result["reason"], 
            "risk_flags": ";".join(risk_flags) if isinstance(risk_flags, list) else "none",
            "issue_type": verdict.get("issue_type", "unknown"), "object_part": verdict.get("object_part", "unknown"),
            "claim_status": verdict.get("claim_status", "not_enough_information"),
            "claim_status_justification": verdict.get("claim_status_justification", ""),
            "supporting_image_ids": ";".join(verdict.get("supporting_image_ids", ["none"])) if isinstance(verdict.get("supporting_image_ids"), list) else "none",
            "valid_image": str(vision_result.get("valid_image", True)).lower(), "severity": verdict.get("severity", "unknown")
        }
    except Exception:
        return build_fallback_row(row)

def build_fallback_row(row):
    return {
        "user_id": row["user_id"], "image_paths": row["image_paths"], "user_claim": row["user_claim"],
        "claim_object": row["claim_object"], "evidence_standard_met": "false",
        "evidence_standard_met_reason": "Error processing", "risk_flags": "none",
        "issue_type": "unknown", "object_part": "unknown", "claim_status": "not_enough_information",
        "claim_status_justification": "Processing error", "supporting_image_ids": "none",
        "valid_image": "false", "severity": "unknown"
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    if args.full:
        df = pd.read_csv(os.path.join(DATASET_DIR, "claims.csv"))
        user_history_dict = load_user_history()
        evidence_df = load_evidence_requirements()
        results = []
        for i, row in df.iterrows():
            print(f"Processing {i+1}/{len(df)}...")
            results.append(process_claim(row, user_history_dict, evidence_df))
        
        output_file = os.path.join(BASE_DIR, "output.csv")
        pd.DataFrame(results).to_csv(output_file, index=False)
        print(f"FINISHED! Results saved to {output_file}")