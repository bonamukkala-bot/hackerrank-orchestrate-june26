import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

VISION_PROMPT = """You are a damage verification specialist reviewing images for insurance claims.

Claim details:
- Object type: {claim_object}
- Claimed damage: {claimed_damage}
- Claimed part: {claimed_part}
- Image IDs in order: {image_id_list}

Return JSON only, no markdown, no explanation:
{{
  "valid_image": true or false,
  "what_is_visible": "describe exactly what you see",
  "claimed_part_visible": true or false,
  "damage_visible": true or false,
  "actual_issue_type": "see ISSUE TYPE RULES below",
  "actual_object_part": "EXACTLY one value from OBJECT_PART list below - never a sentence or phrase",
  "claim_matches_image": true or false,
  "supporting_image_ids": ["img_1"],
  "non_supporting_image_ids": [],
  "image_quality_issues": [],
  "severity": "none/low/medium/high/unknown",
  "image_analysis_notes": "short grounded explanation referencing image IDs"
}}

=== OBJECT_PART RULE (CRITICAL) ===
actual_object_part MUST be exactly one single value copied verbatim from the allowed list for the given object_type below.
NEVER write a sentence, a list of parts, or a location description.
If multiple parts are damaged, pick the SINGLE most prominent damaged part.
If you cannot match what you see to any value in the list, output "unknown" - never invent a new word.

car: front_bumper, rear_bumper, door, hood, windshield, side_mirror, headlight, taillight, fender, quarter_panel, body, unknown
laptop: screen, keyboard, trackpad, hinge, lid, corner, port, base, body, unknown
package: box, package_corner, package_side, seal, label, contents, item, unknown

=== ISSUE TYPE RULES ===
Pick from this list ONLY: dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown
WORKED EXAMPLES (anchor your judgment to these):
- A car bumper with a visible paint scrape, surface intact, no shape change → issue_type: scratch (NOT dent)
- A car bumper visibly pushed inward, surface curve clearly altered → issue_type: dent
- A laptop screen with a thin line crack, screen still fully attached and displaying → issue_type: crack (NOT glass_shatter)
- A laptop screen with visible missing fragments or a hole → issue_type: glass_shatter
- A trackpad that looks physically flat and undamaged, even though the user says it "stopped working" → issue_type: none, damage_visible: false (the malfunction is not visually verifiable)
- A delivery box that looks fully intact (no tears, no crushing) even though the user says it "arrived opened" → issue_type: none, damage_visible: false (an opened box is not the same as a damaged one)

CRITICAL ANTI-BIAS RULE: Your job is to report ONLY what pixels show, never what the claim text implies should be there. If the user describes a serious incident but the image shows the part is intact, you MUST report issue_type "none" — do not let claim severity influence visual severity.

Severity ladder for ambiguous cases - DEFAULT TO THE LOWER (more conservative) CATEGORY unless the image unambiguously shows the more severe one:
- scratch (surface mark, no shape change) is the DEFAULT for any surface-level damage. Only use dent if the surface is visibly pushed in/deformed in 3D, not just marked.
- crack (fracture line, surface still intact, glass still in place) is the DEFAULT for any line/split on glass or screen. Only use glass_shatter if glass/screen pieces are visibly missing, shattered into fragments, or there is a hole through it.
- Do NOT escalate severity just because the claim conversation sounds serious. Base it ONLY on pixels.

none vs unknown - follow this decision order exactly:
1. First ask: "Is the claimed part clearly and fully visible in the image?"
   - If NO → use "unknown" (you cannot assess what you cannot see)
2. If YES, ask: "Is there any visible damage on it?"
   - If NO damage is visible → use "none"
   - If damage IS visible → name the specific issue_type from the list
3. unknown is ONLY for cases where image quality, angle, or cropping prevents you from seeing the claimed part at all.
4. none is ONLY for cases where the part IS visible and is clearly undamaged.

FUNCTIONAL CLAIMS RULE (e.g. "trackpad stopped working", "engine making noise"):
- These describe a malfunction, not necessarily visible damage.
- If you see no external damage on the part, output issue_type "none" - do NOT invent a scratch/dent/crack to match the claim.
- A functional problem with no visible damage should be treated as NOT visually confirmable - lean toward "none" if the part looks physically intact.

OBJECT-SPECIFIC RESTRICTIONS:
- car/laptop claims: NEVER use torn_packaging or crushed_packaging
- package claims: NEVER use dent or glass_shatter

SEVERITY RULES:
- none = no damage visible
- low = minor cosmetic mark, barely noticeable
- medium = clearly visible damage, obvious in image
- high = severe structural damage, broken through, large deformation
- unknown = cannot determine from image (use this whenever issue_type is "unknown")

image_quality_issues allowed values:
blurry_image, cropped_or_obstructed, low_light_or_glare, wrong_angle, wrong_object,
wrong_object_part, damage_not_visible, claim_mismatch, possible_manipulation,
non_original_image, text_instruction_present"""


# ===== Validator / safety net =====

OBJECT_PARTS = {
    "car": {"front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
            "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"},
    "laptop": {"screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown"},
    "package": {"box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown"}
}

ISSUE_TYPES = {"dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
               "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown"}

CAR_LAPTOP_BANNED = {"torn_packaging", "crushed_packaging"}
PACKAGE_BANNED = {"dent", "glass_shatter"}


def validate_and_fix(result: dict, claim_object: str) -> dict:
    """Ensures object_part and issue_type are always valid enum values."""
    allowed_parts = OBJECT_PARTS.get(claim_object, {"unknown"})

    part = result.get("actual_object_part", "unknown")
    if part not in allowed_parts:
        result["actual_object_part"] = "unknown"

    issue = result.get("actual_issue_type", "unknown")
    if issue not in ISSUE_TYPES:
        result["actual_issue_type"] = "unknown"
        result["severity"] = "unknown"
    elif claim_object in ("car", "laptop") and issue in CAR_LAPTOP_BANNED:
        result["actual_issue_type"] = "unknown"
        result["severity"] = "unknown"
    elif claim_object == "package" and issue in PACKAGE_BANNED:
        result["actual_issue_type"] = "unknown"
        result["severity"] = "unknown"

    if result.get("actual_issue_type") == "unknown" and result.get("severity") != "unknown":
        result["severity"] = "unknown"

    return result


def _fallback_result(note: str) -> dict:
    return {
        "valid_image": True,
        "what_is_visible": "Could not get a usable vision response",
        "claimed_part_visible": False,
        "damage_visible": False,
        "actual_issue_type": "unknown",
        "actual_object_part": "unknown",
        "claim_matches_image": False,
        "supporting_image_ids": [],
        "non_supporting_image_ids": [],
        "image_quality_issues": [],
        "severity": "unknown",
        "image_analysis_notes": note[:300]
    }


def analyze_images(images: list, claim_object: str, claimed_damage: str, claimed_part: str) -> dict:
    image_id_list = ", ".join([img["id"] for img in images])

    prompt = VISION_PROMPT.format(
        claim_object=claim_object,
        claimed_damage=claimed_damage,
        claimed_part=claimed_part,
        image_id_list=image_id_list
    )

    content = []
    for img in images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{img['b64']}",
                "detail": "high"
            }
        })
    content.append({"type": "text", "text": prompt})

    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"]
    )

    try:
        response = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[{"role": "user", "content": content}],
            max_tokens=1000
        )
        raw = response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [Vision error: {e}]")
        return _fallback_result(str(e))

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        parsed = json.loads(raw)
        return validate_and_fix(parsed, claim_object)
    except Exception:
        return _fallback_result(raw)