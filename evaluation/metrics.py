from typing import Callable
from code.models import FieldAccuracy

def compare_claim_status(predicted: str, actual: str) -> bool:
    return str(predicted).strip().lower() == str(actual).strip().lower()

def _parse_set(val: str) -> set[str]:
    v = str(val).strip().lower()
    if not v or v == "none":
        return set()
    return {x.strip() for x in v.split(";") if x.strip()}

def compare_risk_flags(predicted: str, actual: str) -> bool:
    """Both are semicolon-joined strings (or 'none'). Compare as SETS after
    splitting (order-independent). Treat 'none' as the empty set."""
    return _parse_set(predicted) == _parse_set(actual)

def compare_supporting_image_ids(predicted: str, actual: str) -> bool:
    """Same set-based comparison pattern as risk_flags."""
    return _parse_set(predicted) == _parse_set(actual)

def compute_field_accuracy(
    field_name: str, 
    predicted_values: list[str], 
    actual_values: list[str],
    comparator: Callable[[str, str], bool] | None = None
) -> FieldAccuracy:
    """If comparator is None, use exact string equality (after stripping whitespace
    and lowercasing). Must raise ValueError if predicted_values and actual_values have
    different lengths."""
    if len(predicted_values) != len(actual_values):
        raise ValueError(f"Length mismatch: {len(predicted_values)} vs {len(actual_values)}")
    
    if not predicted_values:
        return FieldAccuracy(field_name=field_name, total=0, correct=0, accuracy=0.0)

    if comparator is None:
        def exact_match(p: str, a: str) -> bool:
            return str(p).strip().lower() == str(a).strip().lower()
        comparator = exact_match

    correct = 0
    total = len(predicted_values)
    for p, a in zip(predicted_values, actual_values):
        if comparator(p, a):
            correct += 1

    return FieldAccuracy(
        field_name=field_name,
        total=total,
        correct=correct,
        accuracy=correct / total
    )

def compute_confusion_matrix(
    predicted_statuses: list[str], actual_statuses: list[str]
) -> dict[str, dict[str, int]]:
    """Build actual -> predicted -> count nested dict over the 3 claim_status
    values, for the evaluation report's confusion breakdown."""
    statuses = ["supported", "contradicted", "not_enough_information"]
    matrix = {s: {p: 0 for p in statuses} for s in statuses}
    
    for p, a in zip(predicted_statuses, actual_statuses):
        p_clean = str(p).strip().lower()
        a_clean = str(a).strip().lower()
        
        if a_clean not in matrix:
            matrix[a_clean] = {s: 0 for s in statuses}
        if p_clean not in matrix[a_clean]:
            matrix[a_clean][p_clean] = 0
            
        matrix[a_clean][p_clean] += 1
        
    return matrix

def identify_hard_subset(ground_truth_rows: list[dict]) -> set[str]:
    """
    Return the set of user_ids whose ground-truth risk_flags contain ANY of 
    {"wrong_object", "claim_mismatch", "wrong_object_part", "possible_manipulation"}.
    
    This defines the "hard subset" used for separate accuracy reporting, since this is exactly the
    identity/trust-flag-driven ambiguous-outcome pattern identified during dataset analysis (case_002 vs case_019).
    """
    hard_flags = {"wrong_object", "claim_mismatch", "wrong_object_part", "possible_manipulation"}
    hard_users = set()
    
    for row in ground_truth_rows:
        user_id = row.get("user_id")
        if not user_id:
            continue
            
        flags_str = str(row.get("risk_flags", "")).strip().lower()
        if flags_str and flags_str != "none":
            flags = {f.strip() for f in flags_str.split(";")}
            if flags.intersection(hard_flags):
                hard_users.add(user_id)
                
    return hard_users
