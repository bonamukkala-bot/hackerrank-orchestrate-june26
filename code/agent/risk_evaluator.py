def evaluate_risk(user_history: dict, claim_parsed: dict, vision_result: dict) -> list:
    flags = []

    # From user history
    history_flags = user_history.get("history_flags", "none")
    if history_flags and history_flags != "none":
        for f in history_flags.split(";"):
            f = f.strip()
            if f:
                flags.append(f)

    # From claim parsing
    if claim_parsed.get("text_instruction_present"):
        flags.append("text_instruction_present")

    # From vision analysis
    for qflag in vision_result.get("image_quality_issues", []):
        if qflag and qflag not in flags:
            flags.append(qflag)

    # Auto-add manual_review_required if high risk
    rejected = user_history.get("rejected_claim", 0)
    manual = user_history.get("manual_review_claim", 0)
    last90 = user_history.get("last_90_days_claim_count", 0)

    if (rejected >= 2 or last90 >= 4 or manual >= 2) and "manual_review_required" not in flags:
        flags.append("manual_review_required")

    if not flags:
        return ["none"]

    return list(dict.fromkeys(flags))