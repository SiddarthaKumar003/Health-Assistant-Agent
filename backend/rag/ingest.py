"""
Build the medical knowledge index used for RAG.

    python -m backend.rag.ingest                    # MedlinePlus + your files
    python -m backend.rag.ingest --skip-medlineplus # only your files

MedlinePlus health topic summaries (U.S. National Library of Medicine) are
public domain. Your own PDF, TXT and MD files go in backend/knowledge/.
The index is rebuilt from scratch each time.
"""
import argparse
import html
import os
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Iterator, List, Tuple

import httpx

from backend.rag.knowledge_base import DB_PATH
from backend.tools.report_reader import pdf_text

MEDLINEPLUS_PAGE = "https://medlineplus.gov/xml.html"
MEDLINEPLUS_SOURCE = "MedlinePlus, U.S. National Library of Medicine"
KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"
CHUNK_CHARS = 1200

Document = Tuple[str, str, str, str]  # title, text, source, url


def html_to_text(markup: str) -> str:
    markup = re.sub(r"(?i)<(br|/p|/li|/h\d|/ul|/ol)[^>]*>", "\n", markup)
    markup = re.sub(r"(?i)<h\d[^>]*>", "\n", markup)
    text = html.unescape(re.sub(r"<[^>]+>", "", markup))
    return re.sub(r"[ \t]+", " ", text).strip()


def chunk_text(text: str, size: int = CHUNK_CHARS) -> List[str]:
    chunks, current = [], ""
    for paragraph in (p.strip() for p in text.split("\n")):
        while len(paragraph) > size:
            cut = paragraph.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            chunks.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if not paragraph:
            continue
        if current and len(current) + len(paragraph) + 1 > size:
            chunks.append(current)
            current = ""
        current = f"{current}\n{paragraph}".strip()
    if current:
        chunks.append(current)
    return chunks


def medlineplus_documents() -> Iterator[Document]:
    page = httpx.get(MEDLINEPLUS_PAGE, timeout=30, follow_redirects=True)
    page.raise_for_status()
    names = sorted(
        set(re.findall(r"mplus_topics_compressed_\d{4}-\d{2}-\d{2}\.zip", page.text))
    )
    if not names:
        raise RuntimeError("Could not find the MedlinePlus download link.")

    print(f"Downloading {names[-1]} …")
    response = httpx.get(
        "https://medlineplus.gov/xml/" + names[-1],
        timeout=180,
        follow_redirects=True,
    )
    response.raise_for_status()

    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        xml_name = next(n for n in archive.namelist() if n.endswith(".xml"))
        root = ET.fromstring(archive.read(xml_name))

    for topic in root.iter("health-topic"):
        if topic.get("language") != "English":
            continue
        also_called = [a.text for a in topic.findall("also-called") if a.text]
        text = html_to_text(topic.findtext("full-summary") or "")
        if also_called:
            text = "Also called: " + ", ".join(also_called) + "\n" + text
        yield topic.get("title", ""), text, MEDLINEPLUS_SOURCE, topic.get("url", "")


def local_documents(folder: Path) -> Iterator[Document]:
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            text = pdf_text(path.read_bytes())
        elif suffix in (".txt", ".md"):
            text = path.read_text(encoding="utf-8", errors="ignore")
        else:
            continue
        if path.name.lower() == "readme.md" and path.parent == folder:
            continue
        if text.strip():
            yield path.stem.replace("_", " "), text, path.name, ""


def build_index(documents: Iterator[Document], db_path: Path = DB_PATH) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = db_path.with_suffix(".building")
    temporary.unlink(missing_ok=True)

    db = sqlite3.connect(temporary)
    db.execute(
        "CREATE VIRTUAL TABLE chunks USING fts5("
        "title, text, source UNINDEXED, url UNINDEXED, "
        "tokenize='porter unicode61')"
    )
    count = 0
    for title, text, source, url in documents:
        for piece in chunk_text(text):
            db.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                (title, piece, source, url),
            )
            count += 1
    db.commit()
    db.execute("INSERT INTO chunks(chunks) VALUES ('optimize')")
    db.commit()
    db.close()
    os.replace(temporary, db_path)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--skip-medlineplus", action="store_true")
    args = parser.parse_args()

    def documents():
        if not args.skip_medlineplus:
            yield from medlineplus_documents()
        yield from local_documents(KNOWLEDGE_DIR)

    count = build_index(documents())
    print(f"Indexed {count} passages into {DB_PATH}")


if __name__ == "__main__":
    main()
