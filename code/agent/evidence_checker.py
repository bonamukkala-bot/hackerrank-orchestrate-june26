def check_evidence(
    claim_object: str,
    vision_result: dict,
    evidence_requirements: list,
    claimed_part: str
) -> dict:

    claimed_part_visible = vision_result.get("claimed_part_visible", False)
    damage_visible = vision_result.get("damage_visible", False)
    valid_image = vision_result.get("valid_image", True)
    image_quality_issues = vision_result.get("image_quality_issues", [])

    # Hard fail: image completely unusable
    if not valid_image:
        return {
            "evidence_standard_met": False,
            "reason": "Images are not usable for automated review."
        }

    # Hard fail: wrong object entirely
    if "wrong_object" in image_quality_issues:
        return {
            "evidence_standard_met": False,
            "reason": "Images show a different object than the one claimed."
        }

    # Soft fail: claimed part not visible
    if not claimed_part_visible:
        return {
            "evidence_standard_met": False,
            "reason": f"The claimed part ({claimed_part}) is not clearly visible in the submitted images."
        }

    # Soft fail: serious quality issues blocking evaluation
    blocking = {"blurry_image", "low_light_or_glare", "cropped_or_obstructed", "wrong_angle"}
    blocking_present = [f for f in image_quality_issues if f in blocking]

    if blocking_present and not damage_visible:
        return {
            "evidence_standard_met": False,
            "reason": f"Image quality issues prevent evaluation: {', '.join(blocking_present)}."
        }

    # Pass
    return {
        "evidence_standard_met": True,
        "reason": f"The {claimed_part} is visible and the image set is sufficient to evaluate the claim."
    }