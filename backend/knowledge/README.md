# Your medical documents

Put trusted medical documents here as PDF, TXT or MD files, for example
clinical guidelines or hospital patient leaflets. Then rebuild the index:

```bash
.venv/bin/python -m backend.rag.ingest
```

Only add documents you are allowed to use. Text-based PDFs work; scanned
PDFs (photos of pages) have no text to index.

MedlinePlus health topics are downloaded and indexed automatically.
