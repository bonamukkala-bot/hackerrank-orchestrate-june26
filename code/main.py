import os
import sys
import pandas as pd
from agent.claim_parser import parse_claim
from agent.vision_analyzer import analyze_images
from agent.risk_evaluator import evaluate_risk
from agent.evidence_checker import check_evidence
from agent.verdict_synthesizer import synthesize_verdict
from utils.csv_utils import load_user_history, load_evidence_requirements, get_user_history, get_evidence_requirements
from utils.image_utils import prepare_images

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_CSV = os.path.join(os.path.dirname(BASE_DIR), "dataset", "claims.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "output.csv")

def run_submission():
    df = pd.read_csv(DATASET_CSV)
    history = load_user_history()
    evidence = load_evidence_requirements()
    results = []

    for i, row in df.iterrows():
        print(f"Processing {i+1}/{len(df)}...")
        try:
            parsed = parse_claim(row["user_claim"], row["claim_object"])
            imgs = prepare_images(row["image_paths"])
            
            # Agents
            vision = analyze_images(imgs, row["claim_object"], parsed.get("claimed_damage", ""), parsed.get("claimed_part", ""))
            hist = get_user_history(row["user_id"], history)
            risk = evaluate_risk(hist, parsed, vision)
            evid = check_evidence(row["claim_object"], vision, get_evidence_requirements(row["claim_object"], evidence), parsed.get("claimed_part", "unknown"))
            verdict = synthesize_verdict(row["claim_object"], parsed, vision, evid, risk, hist)

            results.append({
                "user_id": row["user_id"], "image_paths": row["image_paths"], "user_claim": row["user_claim"],
                "claim_object": row["claim_object"], "evidence_standard_met": str(evid["evidence_standard_met"]).lower(),
                "evidence_standard_met_reason": evid["reason"], "risk_flags": ";".join(risk),
                "issue_type": verdict.get("issue_type", "unknown"), "object_part": verdict.get("object_part", "unknown"),
                "claim_status": verdict.get("claim_status", "not_enough_information"),
                "claim_status_justification": verdict.get("claim_status_justification", ""),
                "supporting_image_ids": ";".join(verdict.get("supporting_image_ids", ["none"])),
                "valid_image": str(vision.get("valid_image", True)).lower(), "severity": verdict.get("severity", "unknown")
            })
        except Exception:
            results.append({"user_id": row["user_id"], "claim_status": "not_enough_information"})

    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
    print(f"SUCCESS: Saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    run_submission()