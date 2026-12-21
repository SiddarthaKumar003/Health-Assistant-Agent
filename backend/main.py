import logging
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.agents.health_agent import ask_health_agent
from backend.agents.report_analyzer import analyze_report
from backend.agents.symptom_analyzer import Specialist
from backend.tools.doctor_finder import search_doctors
from backend.tools.report_reader import MAX_UPLOAD_BYTES, ReportError, read_report

logger = logging.getLogger(__name__)

app = FastAPI(
    title="HealthMate AI",
    description="Agentic AI Health Assistant",
    version="0.2.0",
)

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"


class Place(BaseModel):
    latitude: Optional[float] = Field(default=None, ge=-90, le=90)
    longitude: Optional[float] = Field(default=None, ge=-180, le=180)
    location: str = Field(default="", max_length=200)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(Place):
    message: str = Field(min_length=1, max_length=2000)
    history: List[HistoryMessage] = Field(default_factory=list, max_length=10)


class DoctorRequest(Place):
    specialty: Specialist = "general physician"


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX_PAGE)


@app.get("/health")
def health():
    return {"message": "HealthMate AI is running"}


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        result = ask_health_agent(
            message=request.message,
            latitude=request.latitude,
            longitude=request.longitude,
            location=request.location.strip(),
            history=[item.model_dump() for item in request.history],
        )
    except Exception as exc:
        # Log only the type: provider errors can echo the user's symptoms.
        logger.error("Health agent failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="The health assistant is not available right now. Please "
            "try again. If this is an emergency, call your local "
            "emergency number.",
        )

    return {"response": result["analysis"]["reply"], **result}


@app.post("/report")
def report(
    file: UploadFile = File(...),
    latitude: Optional[float] = Form(default=None, ge=-90, le=90),
    longitude: Optional[float] = Form(default=None, ge=-180, le=180),
    location: str = Form(default="", max_length=200),
):
    """Explain an uploaded report. The file is read in memory, never saved."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    try:
        analysis = analyze_report(read_report(data))
    except ReportError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("Report analysis failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="The report could not be analyzed right now. Please try "
            "again.",
        )

    doctors = None
    if analysis["show_doctors"]:
        doctors = search_doctors(
            specialty=analysis["specialist"],
            latitude=latitude,
            longitude=longitude,
            location=location.strip(),
        )
    return {"response": analysis["summary"], "analysis": analysis, "doctors": doctors}


@app.post("/doctors")
def doctors(request: DoctorRequest):
    """Search again after the user shares a location, with no model call."""
    return search_doctors(
        specialty=request.specialty,
        latitude=request.latitude,
        longitude=request.longitude,
        location=request.location.strip(),
    )
