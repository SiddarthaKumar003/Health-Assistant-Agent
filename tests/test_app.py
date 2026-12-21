"""Offline tests: the model and Google are replaced, so no API quota is used."""
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from backend.agents.report_analyzer import checked_status
from backend.main import app
from backend.rag import ingest, knowledge_base
from backend.tools.doctor_finder import PLACES_URL, search_doctors
from backend.tools.report_reader import ReportError, read_report
from backend.tools.safety_gateway import assess_safety

client = TestClient(app)
ANALYZE = "backend.agents.health_agent.analyze_symptoms"
POST = "backend.tools.doctor_finder.httpx.post"
SEARCH = "backend.agents.health_agent.search_knowledge"
REPORT = "backend.main.analyze_report"


def analysis(**changes):
    return {
        "reply": "It may be a cold.",
        "possible_conditions": [],
        "self_care": ["Rest"],
        "warning_signs": [],
        "follow_up_questions": [],
        "urgency": "see a doctor",
        "specialist": "general physician",
        "show_doctors": True,
        "location": "",
        "sources_used": [],
        **changes,
    }


def places(status=200):
    body = {
        "places": [
            {
                "displayName": {"text": "City Clinic"},
                "formattedAddress": "1 Main Road",
                "location": {"latitude": 10.0, "longitude": 20.01},
            }
        ]
    }
    return httpx.Response(
        status, json=body, request=httpx.Request("POST", PLACES_URL)
    )


@patch.dict("os.environ", {"GOOGLE_MAPS_API_KEY": "test"})
@patch(SEARCH, return_value=[])
class AppTest(unittest.TestCase):
    def test_safety_levels(self, _search):
        self.assertEqual(assess_safety("I can\u2019t breathe")[0], "emergency")
        self.assertEqual(assess_safety("I want to die")[0], "crisis")
        self.assertEqual(assess_safety("mild cough")[0], "normal")

    def test_emergency_skips_model(self, _search):
        with patch(ANALYZE) as model:
            data = client.post("/chat", json={"message": "severe chest pain"}).json()
        model.assert_not_called()
        self.assertEqual(data["analysis"]["urgency"], "emergency")
        self.assertEqual(data["doctors"]["status"], "needs_location")

    def test_model_emergency_is_escalated(self, _search):
        with patch(ANALYZE, return_value=analysis(urgency="emergency")):
            data = client.post("/chat", json={"message": "left arm hurts"}).json()
        self.assertIn("emergency number", data["response"])
        self.assertEqual(data["analysis"]["specialist"], "hospital")

    def test_chat_returns_address_and_distance(self, _search):
        body = {"message": "cough", "latitude": 10.0, "longitude": 20.0}
        with patch(ANALYZE, return_value=analysis()), patch(
            POST, return_value=places()
        ) as google:
            data = client.post("/chat", json=body).json()
        doctor = data["doctors"]["results"][0]
        self.assertEqual(doctor["address"], "1 Main Road")
        self.assertEqual(doctor["distance_km"], 1.1)
        self.assertNotIn("cough", str(google.call_args))

    def test_city_in_chat_beats_coordinates(self, _search):
        body = {"message": "cough", "latitude": 10.0, "longitude": 20.0}
        with patch(ANALYZE, return_value=analysis(location="Pune")), patch(
            POST, return_value=places()
        ) as google:
            client.post("/chat", json=body)
        self.assertEqual(
            google.call_args.kwargs["json"]["textQuery"],
            "general physician in Pune",
        )

    def test_google_failure_is_reported(self, _search):
        with patch(POST, return_value=places(403)):
            self.assertEqual(search_doctors("dentist", 1, 2)["status"], "error")

    def test_model_failure_is_503(self, _search):
        with patch(ANALYZE, side_effect=RuntimeError("secret")):
            response = client.post("/chat", json={"message": "cough"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("secret", response.text)

    def test_page_loads(self, _search):
        self.assertIn("HealthMate", client.get("/").text)

    def test_chat_shows_only_cited_sources(self, search):
        search.return_value = [
            {"title": "Colds", "text": "...", "source": "MedlinePlus", "url": "u1"},
            {"title": "Flu", "text": "...", "source": "MedlinePlus", "url": "u2"},
        ]
        with patch(ANALYZE, return_value=analysis(sources_used=[2])) as model:
            data = client.post("/chat", json={"message": "cough"}).json()
        self.assertEqual([s["title"] for s in data["analysis"]["sources"]], ["Flu"])
        self.assertEqual(model.call_args.args[1], search.return_value)

    def test_report_endpoint(self, _search):
        result = {"summary": "One value is low.", "show_doctors": False}
        with patch(REPORT, return_value=result) as model:
            response = client.post(
                "/report", files={"file": ("r.txt", b"Hemoglobin 10.2 g/dL")}
            )
        self.assertEqual(response.json()["response"], "One value is low.")
        model.assert_called_once_with("Hemoglobin 10.2 g/dL")

    def test_report_upload_errors(self, _search):
        for data in (b"", b"%PDF-1.4 broken", b"\xff\xfe\x00binary"):
            response = client.post("/report", files={"file": ("r", data)})
            self.assertEqual(response.status_code, 400, data)


class ReportTest(unittest.TestCase):
    def test_status_is_rechecked(self):
        def status(value, limits, given="normal"):
            finding = {"value": value, "reference_range": limits, "status": given}
            return checked_status(finding)

        self.assertEqual(status("10.2", "13.0 - 17.0"), "low")
        self.assertEqual(status("1,250", "150 to 450"), "high")
        self.assertEqual(status("182", "< 200", "high"), "normal")
        self.assertEqual(status("25", ">= 40"), "low")
        self.assertEqual(status("Positive", "Negative", "abnormal"), "abnormal")

    def test_text_report(self):
        self.assertEqual(read_report(b"  TSH 2.1  "), "TSH 2.1")
        with self.assertRaises(ReportError):
            read_report(b"x" * (9 * 1024 * 1024))


class KnowledgeTest(unittest.TestCase):
    def test_build_and_search(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "k.db"
            docs = [
                ("Anemia", "Low hemoglobin means fewer red blood cells.", "Test", ""),
                ("Asthma", "Asthma narrows the airways.", "Test", ""),
            ]
            self.assertEqual(ingest.build_index(iter(docs), db), 2)
            with patch.object(knowledge_base, "DB_PATH", db):
                found = knowledge_base.search_knowledge('my "hemoglobin" is low')
        self.assertEqual([p["title"] for p in found], ["Anemia"])

    def test_chunks_stay_small(self):
        chunks = ingest.chunk_text("word " * 2000)
        self.assertTrue(all(len(c) <= ingest.CHUNK_CHARS for c in chunks))


if __name__ == "__main__":
    unittest.main()
