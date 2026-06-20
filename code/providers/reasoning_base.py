from abc import ABC, abstractmethod
from code.models import ReasoningInput, ClaimDecision

class ReasoningProvider(ABC):
    @abstractmethod
    def decide(self, input_data: ReasoningInput) -> ClaimDecision:
        pass
