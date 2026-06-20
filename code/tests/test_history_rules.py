import pytest
from code.models import HistoryContext
from code.rules.history_rules import build_history_context, propagate_history_risk_flags

def test_build_history_context_known_user():
    lookup = {
        "user_1": HistoryContext(
            user_id="user_1",
            past_claim_count=5,
            accept_claim=4,
            manual_review_claim=1,
            rejected_claim=0,
            last_90_days_claim_count=1,
            history_flags=["user_history_risk"],
            history_summary="Some history"
        )
    }
    
    ctx = build_history_context("user_1", lookup)
    assert ctx.user_id == "user_1"
    assert ctx.past_claim_count == 5
    assert ctx.history_flags == ["user_history_risk"]

def test_build_history_context_unknown_user_safe_default():
    lookup = {}
    
    ctx = build_history_context("unknown_user", lookup)
    
    assert ctx.user_id == "unknown_user"
    assert ctx.past_claim_count == 0
    assert ctx.history_flags == []
    assert ctx.history_summary == "No history on file for this user."

def test_propagate_history_risk_flags_passthrough():
    ctx = HistoryContext(
        user_id="user_2",
        past_claim_count=2,
        accept_claim=1,
        manual_review_claim=0,
        rejected_claim=1,
        last_90_days_claim_count=0,
        history_flags=["user_history_risk", "manual_review_required"],
        history_summary="Has risk flags"
    )
    
    flags = propagate_history_risk_flags(ctx)
    assert flags == ["user_history_risk", "manual_review_required"]
