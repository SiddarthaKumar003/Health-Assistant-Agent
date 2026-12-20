from typing import List, Tuple


CRISIS_SIGNALS = [
    "suicidal",
    "suicide",
    "kill myself",
    "end my life",
    "want to die",
    "hurt myself",
    "harm myself",
]

EMERGENCY_SIGNALS = [
    "severe chest pain",
    "crushing chest pain",
    "difficulty breathing",
    "can't breathe",
    "cant breathe",
    "cannot breathe",
    "severe shortness of breath",
    "loss of consciousness",
    "passed out",
    "unconscious",
    "uncontrolled bleeding",
    "severe bleeding",
    "face drooping",
    "sudden weakness",
    "sudden paralysis",
    "slurred speech",
    "severe allergic reaction",
    "swelling of throat",
    "throat is swelling",
]


def assess_safety(message: str) -> Tuple[str, List[str]]:
    """
    Perform a conservative keyword-based safety screen.

    This is NOT a medical diagnosis or clinical risk assessment. It only
    escalates obvious warning phrases, without waiting for the model. The
    model separately judges urgency for everything that passes.

    Returns "crisis", "emergency" or "normal", plus the matched phrases.
    """

    # macOS and iOS often type a curly apostrophe: can’t -> can't
    text = message.lower().replace("\u2019", "'")

    for level, signals in (
        ("crisis", CRISIS_SIGNALS),
        ("emergency", EMERGENCY_SIGNALS),
    ):
        detected = [signal for signal in signals if signal in text]
        if detected:
            return level, detected

    return "normal", []
