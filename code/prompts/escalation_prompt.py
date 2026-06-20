from code.models import ReasoningInput
from .reasoning_prompt import build_reasoning_prompt

def build_escalation_prompt(input_data: ReasoningInput) -> str:
    base_prompt = build_reasoning_prompt(input_data)
    
    draft = input_data.draft_decision
    draft_str = "No draft provided."
    if draft:
        draft_dict = draft.model_dump(exclude={'needs_escalation', 'escalation_reason'})
        draft_str = str(draft_dict)

    escalation_addition = f"""
A prior fast-pass analysis suggested the following, which you should carefully verify or correct -- do not simply restate it without scrutiny:
{draft_str}

ESCALATION INSTRUCTIONS:
First form your own independent view of what the images show and what conclusion that supports. Then compare it to the draft below. If they agree, you may confirm the draft. If they disagree, explain why and provide your own corrected decision. Do not anchor on the draft's conclusion without this independent check.

Remember to output STRICT JSON ONLY matching the schema.
"""

    return base_prompt + escalation_addition
