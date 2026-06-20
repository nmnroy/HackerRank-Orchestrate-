import pytest
from code.models import HistoryContext, EvidenceRequirementMatch
from code.rules.evidence_rules import build_structured_context

def test_build_structured_context_car_includes_all_scoped_and_car_specific_rules():
    all_reqs = [
        EvidenceRequirementMatch(
            requirement_id="req_1",
            claim_object="car",
            applies_to="all_claims",
            minimum_image_evidence="Need car photo"
        ),
        EvidenceRequirementMatch(
            requirement_id="req_2",
            claim_object="all",
            applies_to="all_claims",
            minimum_image_evidence="Need clear photo"
        ),
        EvidenceRequirementMatch(
            requirement_id="req_3",
            claim_object="laptop",
            applies_to="all_claims",
            minimum_image_evidence="Need laptop photo"
        )
    ]
    
    history_lookup = {
        "user_1": HistoryContext(
            user_id="user_1",
            past_claim_count=1,
            accept_claim=1,
            manual_review_claim=0,
            rejected_claim=0,
            last_90_days_claim_count=1,
            history_flags=[],
            history_summary="Good history"
        )
    }
    
    ctx = build_structured_context("user_1", "car", history_lookup, all_reqs)
    
    assert ctx.user_id == "user_1"
    assert ctx.claim_object == "car"
    assert ctx.history.user_id == "user_1"
    
    req_ids = [r.requirement_id for r in ctx.matched_requirements]
    assert "req_1" in req_ids
    assert "req_2" in req_ids
    assert "req_3" not in req_ids

def test_build_structured_context_unknown_user_still_returns_valid_context():
    all_reqs = []
    history_lookup = {}
    
    ctx = build_structured_context("unknown_user", "package", history_lookup, all_reqs)
    
    assert ctx.user_id == "unknown_user"
    assert ctx.claim_object == "package"
    assert ctx.history.past_claim_count == 0
    assert ctx.history.history_flags == []
    assert len(ctx.matched_requirements) == 0
