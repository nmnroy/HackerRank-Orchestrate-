# pyrefly: ignore [missing-import]
from loguru import logger
from code.models import ClaimDecision, VisionReport, EscalationDecision, EscalationTrigger

# A starting point subject to calibration against the sample set in Chunk 8
CONFIDENCE_THRESHOLD = 0.65

AMBIGUOUS_FLAG_PAIRS = {
    "wrong_object",
    "claim_mismatch",
    "wrong_object_part",
    "possible_manipulation"
}

def evaluate_escalation(
    draft: ClaimDecision,
    vision_reports: list[VisionReport],
) -> EscalationDecision:
    """
    Evaluate whether a draft decision requires escalation based on specific triggers.
    """
    triggers = []

    # 1. low_confidence
    low_confidence = draft.confidence < CONFIDENCE_THRESHOLD
    triggers.append(EscalationTrigger(reason="low_confidence", triggered=low_confidence))

    # 2. vision_low_confidence
    vision_low_confidence = any(report.confidence < 0.4 for report in vision_reports)
    triggers.append(EscalationTrigger(reason="vision_low_confidence", triggered=vision_low_confidence))

    # 3. ambiguous_identity_or_trust_flag
    ambiguous_flag = False
    if draft.claim_status != "supported":
        if set(draft.risk_flags).intersection(AMBIGUOUS_FLAG_PAIRS):
            ambiguous_flag = True
    triggers.append(EscalationTrigger(reason="ambiguous_identity_or_trust_flag", triggered=ambiguous_flag))

    # 4. multi_image_disagreement
    # Heuristic: compare the first detected object string from each non-empty objects_detected list.
    multi_disagreement = False
    if len(vision_reports) > 1:
        detected_objects = set()
        for report in vision_reports:
            if report.objects_detected:
                first_obj = report.objects_detected[0].strip().lower()
                detected_objects.add(first_obj)
        if len(detected_objects) > 1:
            multi_disagreement = True
    triggers.append(EscalationTrigger(reason="multi_image_disagreement", triggered=multi_disagreement))

    should_escalate = low_confidence or vision_low_confidence or ambiguous_flag or multi_disagreement

    decision = EscalationDecision(
        should_escalate=should_escalate,
        triggers=triggers
    )

    logger.info(f"ESCALATION_DECISION: should_escalate={should_escalate} | summary={decision.summary()}")
    
    return decision

def apply_escalation_decision(
    draft: ClaimDecision, escalation: EscalationDecision
) -> ClaimDecision:
    """
    Return a COPY of draft annotated with needs_escalation and escalation_reason.
    """
    updated_draft = draft.model_copy()
    updated_draft.needs_escalation = escalation.should_escalate
    updated_draft.escalation_reason = escalation.summary()
    return updated_draft
