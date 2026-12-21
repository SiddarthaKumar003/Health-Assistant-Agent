"""
HealthMate agent flow:

    safety_gateway --emergency--> emergency_response --+
          |                                            +--> doctors --> END
          +--------normal-------> symptom_analysis ----+

There is at most one model call per message.
"""
from typing import Annotated, Dict, List, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from backend.agents.symptom_analyzer import analyze_symptoms
from backend.rag.knowledge_base import cited_sources, search_knowledge
from backend.tools.doctor_finder import search_doctors
from backend.tools.safety_gateway import assess_safety

EMERGENCY_REPLY = (
    "This could be an emergency. Please call your local emergency number now "
    "(112 in India and Europe, 911 in the US) or go to the nearest hospital. "
    "Do not wait for an online answer, and do not drive yourself."
)

CRISIS_REPLY = (
    "I'm really sorry you're going through this. You deserve support right "
    "now. If you might act on these thoughts, call your local emergency number "
    "(112 in India and Europe, 911 in the US) or go to the nearest hospital. "
    "You can also call a crisis line: 14416 (Tele-MANAS) in India, or 988 in "
    "the US. If you can, stay with someone you trust."
)


class HealthState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    latitude: Optional[float]
    longitude: Optional[float]
    location: str
    risk_level: str
    analysis: Dict
    doctors: Optional[Dict]


def safety_gateway(state: HealthState):
    risk_level, _ = assess_safety(state["messages"][-1].content)
    return {"risk_level": risk_level}


def emergency_response(state: HealthState):
    crisis = state["risk_level"] == "crisis"
    return {
        "analysis": {
            "reply": CRISIS_REPLY if crisis else EMERGENCY_REPLY,
            "possible_conditions": [],
            "self_care": [],
            "warning_signs": [],
            "follow_up_questions": [],
            "urgency": "emergency",
            "specialist": "hospital",
            "show_doctors": True,
            "location": "",
            "sources": [],
        }
    }


def symptom_analysis(state: HealthState):
    # Search with the latest few user messages, so follow-ups keep context.
    recent = [m.content for m in state["messages"][-5:] if m.type == "human"]
    references = search_knowledge(" ".join(recent))

    analysis = analyze_symptoms(state["messages"], references)
    analysis["sources"] = cited_sources(
        references, analysis.pop("sources_used")
    )

    if analysis["urgency"] == "emergency":
        analysis["reply"] = EMERGENCY_REPLY + "\n\n" + analysis["reply"]
        analysis["specialist"] = "hospital"
        analysis["show_doctors"] = True
        # Home remedies would only distract here.
        analysis["self_care"] = []

    return {"analysis": analysis}


def find_doctors(state: HealthState):
    analysis = state["analysis"]
    if not analysis["show_doctors"]:
        return {"doctors": None}

    return {
        "doctors": search_doctors(
            specialty=analysis["specialist"],
            latitude=state.get("latitude"),
            longitude=state.get("longitude"),
            # A place named in the chat wins over the saved location.
            location=analysis["location"] or state.get("location") or "",
            prefer_text=bool(analysis["location"]),
        )
    }


builder = StateGraph(HealthState)
builder.add_node("safety_gateway", safety_gateway)
builder.add_node("emergency_response", emergency_response)
builder.add_node("symptom_analysis", symptom_analysis)
builder.add_node("find_doctors", find_doctors)

builder.add_edge(START, "safety_gateway")
builder.add_conditional_edges(
    "safety_gateway",
    lambda state: (
        "symptom_analysis"
        if state["risk_level"] == "normal"
        else "emergency_response"
    ),
    ["symptom_analysis", "emergency_response"],
)
builder.add_edge("emergency_response", "find_doctors")
builder.add_edge("symptom_analysis", "find_doctors")
builder.add_edge("find_doctors", END)

health_graph = builder.compile()


def ask_health_agent(
    message: str,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    location: str = "",
    history: Optional[List[Dict]] = None,
) -> Dict:
    result = health_graph.invoke(
        {
            "messages": [
                *(history or []),
                {"role": "user", "content": message},
            ],
            "latitude": latitude,
            "longitude": longitude,
            "location": location,
        }
    )
    return {"analysis": result["analysis"], "doctors": result["doctors"]}
