# pyrefly: ignore [missing-import]
from loguru import logger
from code.models import HistoryContext

def build_history_context(user_id: str, history_lookup: dict[str, HistoryContext]) -> HistoryContext:
    """
    Look up user_id in history_lookup (built by data_loader.load_user_history).
    If user_id is not found, log a WARNING (a claim for an unknown user is
    unusual but should not crash the pipeline) and return a default
    HistoryContext with past_claim_count=0, all counts 0, history_flags=[],
    history_summary="No history on file for this user." — this is a safe,
    non-risky default; do NOT default to a risky flag just because the user is
    unknown, since that would bias the system toward unwarranted suspicion.
    """
    if user_id not in history_lookup:
        logger.warning(f"User ID {user_id} not found in history lookup, returning default context")
        return HistoryContext(
            user_id=user_id,
            past_claim_count=0,
            accept_claim=0,
            manual_review_claim=0,
            rejected_claim=0,
            last_90_days_claim_count=0,
            history_flags=[],
            history_summary="No history on file for this user."
        )
    return history_lookup[user_id]

def propagate_history_risk_flags(history: HistoryContext) -> list[str]:
    """
    Return history.history_flags exactly as-is (already a list from the loader).
    This function exists as a named, testable seam even though it's currently a
    passthrough, because the propagation RULE (copy verbatim into claim risk_flags,
    regardless of claim outcome) is a deliberate design decision that must not be
    accidentally changed by a future edit without a clear function boundary to
    review.
    """
    return list(history.history_flags)
