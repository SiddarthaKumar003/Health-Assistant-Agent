# Health-Assistant-Agent
HealthMate is an Agentic AI-powered health assistant designed to provide personalized health information, symptom guidance, medical knowledge retrieval, and health-report explanations through an intelligent conversational interface.


## Features

- Describe your symptoms and see possible health issues (not a diagnosis).
- Emergency warning signs are caught first, without waiting for the AI model.
- See nearby doctors with address, phone, distance, opening status and map link.
  You book by phone or on the clinic's website.
- Upload a lab report (PDF, JPG, PNG, WEBP or text) and have it explained.
  The app reads it in memory and does not save it. Its content is sent to Groq.
- Answers use trusted medical documents (RAG) and show their sources.

## Run

The AI model runs on Groq's servers, so this works well on a small laptop.
Put `GROQ_API_KEY` and `GOOGLE_MAPS_API_KEY` in `.env`. The Google key needs
"Places API (New)" enabled.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m backend.rag.ingest   # build the medical index (about 5 MB)
.venv/bin/python -m uvicorn backend.main:app
```

Open http://localhost:8000

To add your own medical documents, see `backend/knowledge/README.md`.

Run the tests with `.venv/bin/python -m unittest discover tests`.
