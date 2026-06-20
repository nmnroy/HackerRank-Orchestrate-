from enum import Enum

class ClaimObject(str, Enum):
    CAR = "car"
    LAPTOP = "laptop"
    PACKAGE = "package"

class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFORMATION = "not_enough_information"

class IssueType(str, Enum):
    DENT = "dent"
    SCRATCH = "scratch"
    CRACK = "crack"
    GLASS_SHATTER = "glass_shatter"
    BROKEN_PART = "broken_part"
    MISSING_PART = "missing_part"
    TORN_PACKAGING = "torn_packaging"
    CRUSHED_PACKAGING = "crushed_packaging"
    WATER_DAMAGE = "water_damage"
    STAIN = "stain"
    NONE = "none"
    UNKNOWN = "unknown"

class Severity(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"

class RiskFlag(str, Enum):
    NONE = "none"
    BLURRY_IMAGE = "blurry_image"
    CROPPED_OR_OBSTRUCTED = "cropped_or_obstructed"
    LOW_LIGHT_OR_GLARE = "low_light_or_glare"
    WRONG_ANGLE = "wrong_angle"
    WRONG_OBJECT = "wrong_object"
    WRONG_OBJECT_PART = "wrong_object_part"
    DAMAGE_NOT_VISIBLE = "damage_not_visible"
    CLAIM_MISMATCH = "claim_mismatch"
    POSSIBLE_MANIPULATION = "possible_manipulation"
    NON_ORIGINAL_IMAGE = "non_original_image"
    TEXT_INSTRUCTION_PRESENT = "text_instruction_present"
    USER_HISTORY_RISK = "user_history_risk"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"

CAR_PARTS = [
    "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
    "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"
]

LAPTOP_PARTS = [
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base",
    "body", "unknown"
]

PACKAGE_PARTS = [
    "box", "package_corner", "package_side", "seal", "label", "contents",
    "item", "unknown"
]

OBJECT_PART_MAP = {
    ClaimObject.CAR: CAR_PARTS,
    ClaimObject.LAPTOP: LAPTOP_PARTS,
    ClaimObject.PACKAGE: PACKAGE_PARTS
}

RISK_FLAG_CANONICAL_ORDER = [
    RiskFlag.BLURRY_IMAGE, RiskFlag.LOW_LIGHT_OR_GLARE, RiskFlag.CROPPED_OR_OBSTRUCTED,
    RiskFlag.WRONG_ANGLE, RiskFlag.DAMAGE_NOT_VISIBLE,
    RiskFlag.WRONG_OBJECT, RiskFlag.WRONG_OBJECT_PART, RiskFlag.CLAIM_MISMATCH,
    RiskFlag.NON_ORIGINAL_IMAGE, RiskFlag.POSSIBLE_MANIPULATION,
    RiskFlag.TEXT_INSTRUCTION_PRESENT,
    RiskFlag.USER_HISTORY_RISK,
    RiskFlag.MANUAL_REVIEW_REQUIRED,
]

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object", "evidence_standard_met",
    "evidence_standard_met_reason", "risk_flags", "issue_type", "object_part", "claim_status",
    "claim_status_justification", "supporting_image_ids", "valid_image", "severity"
]
