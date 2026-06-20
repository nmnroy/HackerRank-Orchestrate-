# pyrefly: ignore [missing-import]
from loguru import logger
from code.constants import RISK_FLAG_CANONICAL_ORDER

def derive_manual_review_flag(
    draft_claim_status: str,
    current_risk_flags: list[str],
) -> bool:
    """
    Implements the SECOND source of manual_review_required, independent of history
    propagation (which already happened earlier via propagate_history_risk_flags).
    Returns True (meaning: add manual_review_required to risk_flags, if not already
    present) when EITHER:
      (a) draft_claim_status == "contradicted" -- ALWAYS true for contradicted
          claims, regardless of any other flag, based on the rule that 100% of
          contradicted sample rows carried manual_review_required.
      (b) draft_claim_status == "not_enough_information" AND current_risk_flags
          contains "wrong_object" OR "claim_mismatch" -- i.e. insufficient evidence
          that ALSO involves an identity/trust signal, not just a plain quality
          issue (blurry, wrong_angle, low_light_or_glare, cropped_or_obstructed,
          damage_not_visible ALONE do not trigger this).
    Returns False otherwise (a plain quality-driven not_enough_information case, or
    any supported case that has no history-driven reason already, gets no flag added
    by this function).
    This logic is empirically reverse-engineered from labeled sample data:
    case_002 triggers via wrong_object/claim_mismatch + not_enough_information;
    case_006 is not_enough_information from a pure quality issue and correctly does NOT get this flag;
    case_005/008/014/019/020 are contradicted and DO get this flag regardless of their other flags.
    """
    if draft_claim_status == "contradicted":
        return True
    
    if draft_claim_status == "not_enough_information":
        if "wrong_object" in current_risk_flags or "claim_mismatch" in current_risk_flags:
            return True
            
    return False

def canonicalize_risk_flags(flags: list[str]) -> list[str]:
    """
    Given an arbitrary list of risk flag strings (possibly with duplicates, possibly
    unordered, possibly containing 'none' alongside real flags by mistake), return a
    clean, deduplicated list sorted according to constants.RISK_FLAG_CANONICAL_ORDER.
    Rules:
      - If the deduplicated set is empty, OR the only value present is 'none',
        return ['none'] (a list containing the single string 'none') -- the caller
        is responsible for joining this into "none" string at final CSV-writing time
        via models.join_flags, this function returns a list, not a string.
      - If the set contains 'none' AND other real flags, drop 'none' (a real flag
        present means 'none' is contradictory and should not also appear).
      - Sort remaining flags by their index in RISK_FLAG_CANONICAL_ORDER; any flag
        not found in the canonical order list (should not happen given the enum, but
        be defensive) sorts last, log a WARNING if this occurs since it indicates an
        out-of-vocabulary flag slipped through.
    """
    if not flags:
        return ["none"]
        
    unique_flags = list(set(flags))
    
    if len(unique_flags) == 1 and unique_flags[0] == "none":
        return ["none"]
        
    if "none" in unique_flags:
        unique_flags.remove("none")
        
    if not unique_flags:
        return ["none"]
        
    canonical_list = [f.value for f in RISK_FLAG_CANONICAL_ORDER]
    
    def sort_key(flag: str) -> tuple[int, str]:
        try:
            return (canonical_list.index(flag), flag)
        except ValueError:
            logger.warning(f"Out-of-vocabulary flag encountered during canonicalization: {flag}")
            return (len(canonical_list), flag)
            
    return sorted(unique_flags, key=sort_key)
