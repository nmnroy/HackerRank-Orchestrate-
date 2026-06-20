import json
# pyrefly: ignore [missing-import]
from loguru import logger
# pyrefly: ignore [missing-import]
from groq import Groq
from tenacity import retry, wait_exponential, stop_after_attempt

from code.config import AppConfig
from code.models import ReasoningInput, ClaimDecision
from code.constants import ClaimStatus, IssueType, Severity, ClaimObject, OBJECT_PART_MAP
from code.rules.risk_flag_rules import derive_manual_review_flag, canonicalize_risk_flags
from .reasoning_base import ReasoningProvider
from code.prompts.reasoning_prompt import build_reasoning_prompt
from code.prompts.escalation_prompt import build_escalation_prompt

# IMPORTANT MODEL NAME CAVEAT: 
# The exact Groq model slugs for "Llama 4 Maverick" and "DeepSeek R1" 
# must be verified against Groq's current model list at implementation time 
# (model availability and exact slug strings change). 
# Read config.groq_model_fast and config.groq_model_escalation from AppConfig.
# Check Groq's model documentation for the exact source of truth.

class GroqReasoningProvider(ReasoningProvider):
    def __init__(self, config: AppConfig, escalation: bool = False):
        self.config = config
        self.escalation = escalation
        self.client = Groq(api_key=config.groq_api_key)
        
        if self.escalation:
            self.model_name = config.groq_model_escalation
            self.prompt_builder = build_escalation_prompt
        else:
            self.model_name = config.groq_model_fast
            self.prompt_builder = build_reasoning_prompt

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True
    )
    def _call_api(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        return response.choices[0].message.content

    def decide(self, input_data: ReasoningInput) -> ClaimDecision:
        logger.info(f"Starting Groq Reasoning (escalation={self.escalation}) for claim_object={input_data.claim_object}")
        
        prompt = self.prompt_builder(input_data)
        
        try:
            raw_response = self._call_api(prompt)
            data = json.loads(raw_response)
        except Exception as e:
            logger.error(f"Reasoning provider failed after retries: {e}")
            
            # Safe failure mode
            safe_flags = input_data.structured_context.history.history_flags.copy()
            safe_flags.append("manual_review_required")
            final_flags = canonicalize_risk_flags(safe_flags)
            
            return ClaimDecision(
                evidence_standard_met=False,
                evidence_standard_met_reason="Reasoning provider failed after retries.",
                risk_flags=final_flags,
                issue_type="unknown",
                object_part="unknown",
                claim_status="not_enough_information",
                claim_status_justification="Reasoning provider failed after retries; defaulting to not_enough_information pending manual review.",
                supporting_image_ids=[],
                valid_image=True,
                severity="unknown",
                confidence=0.0,
                needs_escalation=False,
                escalation_reason=None
            )

        # Validate and coerce enum fields
        claim_status = data.get("claim_status", "")
        if claim_status not in [e.value for e in ClaimStatus]:
            logger.warning(f"Coercing invalid claim_status '{claim_status}' to 'not_enough_information'")
            claim_status = "not_enough_information"
            
        issue_type = data.get("issue_type", "")
        if issue_type not in [e.value for e in IssueType]:
            logger.warning(f"Coercing invalid issue_type '{issue_type}' to 'unknown'")
            issue_type = "unknown"
            
        severity = data.get("severity", "")
        if severity not in [e.value for e in Severity]:
            logger.warning(f"Coercing invalid severity '{severity}' to 'unknown'")
            severity = "unknown"
            
        object_part = data.get("object_part", "")
        try:
            claim_obj = ClaimObject(input_data.claim_object)
            allowed_parts = OBJECT_PART_MAP.get(claim_obj, [])
        except ValueError:
            allowed_parts = []
            
        if object_part not in allowed_parts:
            logger.warning(f"Coercing invalid object_part '{object_part}' to 'unknown'")
            object_part = "unknown"

        # Handle risk_flags
        risk_flags = data.get("risk_flags", [])
        if not isinstance(risk_flags, list):
            risk_flags = []
            
        # 1. Ensure history flags are present
        for h_flag in input_data.structured_context.history.history_flags:
            if h_flag not in risk_flags:
                risk_flags.append(h_flag)
                
        # 2. Derive manual review flag
        if derive_manual_review_flag(claim_status, risk_flags):
            if "manual_review_required" not in risk_flags:
                risk_flags.append("manual_review_required")
                
        # 3. Canonicalize
        risk_flags = canonicalize_risk_flags(risk_flags)

        decision = ClaimDecision(
            evidence_standard_met=data.get("evidence_standard_met", False),
            evidence_standard_met_reason=data.get("evidence_standard_met_reason") or "",
            risk_flags=risk_flags,
            issue_type=issue_type,
            object_part=object_part,
            claim_status=claim_status,
            claim_status_justification=data.get("claim_status_justification") or "",
            supporting_image_ids=data.get("supporting_image_ids", []),
            valid_image=data.get("valid_image", True),
            severity=severity,
            confidence=data.get("confidence", 0.5),
            needs_escalation=False,
            escalation_reason=None
        )

        logger.info(f"Groq Reasoning completed successfully with claim_status={decision.claim_status}, confidence={decision.confidence}")
        return decision
