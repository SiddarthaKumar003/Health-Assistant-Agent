"""Offline tests: the model and Google are replaced, so no API quota is used."""
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from backend.main import app
from backend.tools.doctor_finder import PLACES_URL, search_doctors
from backend.tools.safety_gateway import assess_safety

client = TestClient(app)
ANALYZE = "backend.agents.health_agent.analyze_symptoms"
POST = "backend.tools.doctor_finder.httpx.post"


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
class AppTest(unittest.TestCase):
    def test_safety_levels(self):
        self.assertEqual(assess_safety("I can\u2019t breathe")[0], "emergency")
        self.assertEqual(assess_safety("I want to die")[0], "crisis")
        self.assertEqual(assess_safety("mild cough")[0], "normal")

    def test_emergency_skips_model(self):
        with patch(ANALYZE) as model:
            data = client.post("/chat", json={"message": "severe chest pain"}).json()
        model.assert_not_called()
        self.assertEqual(data["analysis"]["urgency"], "emergency")
        self.assertEqual(data["doctors"]["status"], "needs_location")

    def test_model_emergency_is_escalated(self):
        with patch(ANALYZE, return_value=analysis(urgency="emergency")):
            data = client.post("/chat", json={"message": "left arm hurts"}).json()
        self.assertIn("emergency number", data["response"])
        self.assertEqual(data["analysis"]["specialist"], "hospital")

    def test_chat_returns_address_and_distance(self):
        body = {"message": "cough", "latitude": 10.0, "longitude": 20.0}
        with patch(ANALYZE, return_value=analysis()), patch(
            POST, return_value=places()
        ) as google:
            data = client.post("/chat", json=body).json()
        doctor = data["doctors"]["results"][0]
        self.assertEqual(doctor["address"], "1 Main Road")
        self.assertEqual(doctor["distance_km"], 1.1)
        self.assertNotIn("cough", str(google.call_args))

    def test_city_in_chat_beats_coordinates(self):
        body = {"message": "cough", "latitude": 10.0, "longitude": 20.0}
        with patch(ANALYZE, return_value=analysis(location="Pune")), patch(
            POST, return_value=places()
        ) as google:
            client.post("/chat", json=body)
        self.assertEqual(
            google.call_args.kwargs["json"]["textQuery"],
            "general physician in Pune",
        )

    def test_google_failure_is_reported(self):
        with patch(POST, return_value=places(403)):
            self.assertEqual(search_doctors("dentist", 1, 2)["status"], "error")

    def test_model_failure_is_503(self):
        with patch(ANALYZE, side_effect=RuntimeError("secret")):
            response = client.post("/chat", json={"message": "cough"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("secret", response.text)

    def test_page_loads(self):
        self.assertIn("HealthMate", client.get("/").text)


if __name__ == "__main__":
    unittest.main()
