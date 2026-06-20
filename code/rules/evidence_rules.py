from code.models import HistoryContext, EvidenceRequirementMatch, StructuredContext
from code.rules.history_rules import build_history_context
from code.data_loader import match_requirements_for_object

def build_structured_context(
    user_id: str,
    claim_object: str,
    history_lookup: dict[str, HistoryContext],
    all_requirements: list[EvidenceRequirementMatch],
) -> StructuredContext:
    """
    Combine build_history_context() and data_loader.match_requirements_for_object()
    into one StructuredContext. This is the single entry point Chunk 4's reasoning
    provider will call before constructing its prompt.
    """
    history_context = build_history_context(user_id, history_lookup)
    matched_reqs = match_requirements_for_object(claim_object, all_requirements)
    
    return StructuredContext(
        user_id=user_id,
        claim_object=claim_object,
        history=history_context,
        matched_requirements=matched_reqs
    )
