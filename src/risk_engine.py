"""Decides ALLOW, REVIEW or BLOCK for a UPI transaction.

    BLOCK   fraud probability is high
    REVIEW  fraud probability is moderate, OR
            a large amount comes with a new device or unusual location
    ALLOW   everything else

The scenario model only explains a flagged transaction; it never decides.
"""
from dataclasses import dataclass
from enum import Enum
from typing import List


class Decision(str, Enum):
    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


ACTIONS = {
    Decision.ALLOW: "Process normally.",
    Decision.REVIEW: "Ask for extra authentication; send to fraud review if it fails.",
    Decision.BLOCK: "Decline and send to fraud investigation.",
}


@dataclass
class RiskEvaluation:
    transaction_id: str
    decision: Decision
    risk_score: float            # 0-100, the model's fraud score
    fraud_probability: float     # 0-1
    predicted_scenario: str
    triggers: List[str]
    action_notes: str
    
class UPIRiskEngine:
    def __init__(self, block_threshold: float = 0.554, review_threshold: float = 0.101,
                 high_amount_threshold: float = 25000.0):
        if not 0 <= review_threshold < block_threshold <= 1:
            raise ValueError("Need 0 <= review_threshold < block_threshold <= 1.")
        self.block_threshold = block_threshold
        self.review_threshold = review_threshold
        self.high_amount_threshold = high_amount_threshold

    def evaluate(self, transaction_id: str, amount: float, fraud_prob: float,
                 predicted_scenario: str = "unclear",
                 device_is_new: bool = False,
                 location_mismatch: bool = False) -> RiskEvaluation:
        # comparisons with NaN are False, so these also reject NaN
        if not 0 <= fraud_prob <= 1:
            raise ValueError(f"fraud_prob must be between 0 and 1, got {fraud_prob}.")
        if not amount >= 0:
            raise ValueError(f"amount must be zero or more, got {amount}.")

        risky_large_payment = (amount >= self.high_amount_threshold
                               and (device_is_new or location_mismatch))

        if fraud_prob >= self.block_threshold:
            decision = Decision.BLOCK
            triggers = [f"High fraud probability ({fraud_prob:.2f})"]
        else:
            triggers = []
            if fraud_prob >= self.review_threshold:
                triggers.append(f"Moderate fraud probability ({fraud_prob:.2f})")
            if risky_large_payment:
                triggers.append("Large payment from a new device or unusual location")
            decision = Decision.REVIEW if triggers else Decision.ALLOW

        return RiskEvaluation(
            transaction_id=transaction_id,
            decision=decision,
            risk_score=round(float(fraud_prob) * 100, 1),
            fraud_probability=float(fraud_prob),
            predicted_scenario="Clean" if decision == Decision.ALLOW else predicted_scenario,
            triggers=triggers or ["Passed all checks"],
            action_notes=ACTIONS[decision],
        )