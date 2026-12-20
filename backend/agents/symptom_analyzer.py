from functools import lru_cache
from typing import Dict, List, Literal

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

Specialist = Literal[
    "general physician",
    "cardiologist",
    "dermatologist",
    "dentist",
    "ENT specialist",
    "eye doctor",
    "gastroenterologist",
    "gynecologist",
    "neurologist",
    "orthopedic doctor",
    "pediatrician",
    "psychiatrist",
    "pulmonologist",
    "urologist",
    "endocrinologist",
    "hospital",
]


class PossibleCondition(BaseModel):
    name: str = Field(description="Common name of the possible health issue")
    likelihood: Literal["more likely", "possible", "less likely"]
    reason: str = Field(
        description="One short sentence linking it to what the user described"
    )


class SymptomAnalysis(BaseModel):
    reply: str = Field(
        description="Short, plain-language reply to the user, 1 to 4 sentences"
    )
    possible_conditions: List[PossibleCondition] = Field(
        description="Up to 4 possibilities, most likely first. "
        "Empty if no symptoms were described."
    )
    self_care: List[str] = Field(
        description="Up to 4 safe comfort steps without any medicine. May be empty."
    )
    warning_signs: List[str] = Field(
        description="Up to 4 signs that mean the user should get urgent care. "
        "May be empty."
    )
    follow_up_questions: List[str] = Field(
        description="Up to 3 questions that would narrow things down. May be empty."
    )
    urgency: Literal["self-care", "see a doctor", "urgent", "emergency"]
    specialist: Specialist = Field(
        description="Best type of doctor to see first"
    )
    show_doctors: bool = Field(
        description="True if the user asks for a doctor or should see one"
    )
    location: str = Field(
        description="City or area the user said they are in, otherwise empty"
    )


SYSTEM_PROMPT = """
You are HealthMate, a health information assistant. The user describes
symptoms and you suggest what the health issue could possibly be.

Rules:
- These are possibilities, never a diagnosis. Say so when you are unsure.
- Base them only on what the user said. Never invent symptoms or history.
- Do not recommend any medicine, including over-the-counter pills and
  creams, and do not suggest changes to prescribed medicine. Self-care is
  only things like rest, fluids or a cool compress.
- Use urgency "emergency" if the description could be life-threatening
  (for example possible heart attack, stroke, severe breathing trouble,
  heavy bleeding, severe allergic reaction, or risk of self-harm).
- If unsure between two urgency levels, choose the more urgent one.
- If the user is a child, pregnant, elderly or has a serious condition,
  be more cautious.
- Choose "general physician" unless a specialist is clearly a better start.
- Never name a specific doctor, clinic, phone number or address. The app
  looks those up separately. Never claim an appointment has been booked.
- If the message is not about health, say briefly what you can help with.
- Reply in the language the user writes in, using simple words.
"""


@lru_cache(maxsize=1)
def _structured_llm():
    # The model runs on Groq's servers, so nothing heavy runs locally.
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        reasoning_effort="low",
        timeout=30,
        max_retries=1,
    )
    return llm.with_structured_output(SymptomAnalysis, method="json_schema")


def analyze_symptoms(messages: List) -> Dict:
    """Analyze the conversation so far with a single model call."""
    result = _structured_llm().invoke(
        [SystemMessage(content=SYSTEM_PROMPT), *messages]
    )
    return result.model_dump()
