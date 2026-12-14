"""Ingest PDF and DOCX policy files into sections with headings and page numbers.

raw files + manifest.json -> parse -> validate -> data/processed/file_documents.json.
The manifest supplies id, title and department: metadata that permissions depend
on comes from an owner, never from guessing at file content.
"""

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader

from enterprise_data_intelligence.config import PROCESSED_DIR, RAW_DIR
from enterprise_data_intelligence.models import Document

POLICY_DIR = RAW_DIR / "policies"
FILE_DOCUMENTS_PATH = PROCESSED_DIR / "file_documents.json"
MAX_BYTES = 20 * 1024 * 1024  # files are untrusted input: bound the work
MAX_PAGES = 300
NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][^.!?]{0,70}$")  # "3. Hotels"


@dataclass(frozen=True)
class Section:
    heading: str
    text: str
    page: int | None  # 1-based start page; None for DOCX (no fixed pages)


@dataclass(frozen=True)
class FileDocument:
    id: int
    title: str
    department: str
    source: str
    sections: list[Section]

    def as_document(self) -> Document:
        """Flat view for counts, resources and permissions."""
        text = "\n\n".join(f"{s.heading}\n{s.text}" for s in self.sections)
        return Document(self.id, self.title, self.department, text)


class ManifestEntry(BaseModel):
    id: int = Field(gt=0)
    file: str = Field(pattern=r"^[\w.-]+\.(pdf|docx)$")  # no paths: stays in the folder
    title: str = Field(min_length=1, max_length=200)
    department: str = Field(pattern=r"^(HR|Finance|IT)$")


def running_lines(pages: list[list[str]]) -> set[str]:
    """Lines repeated on most pages are headers/footers, not content."""
    if len(pages) < 2:
        return set()
    counts = Counter(line for page in pages for line in set(page))
    return {line for line, n in counts.items() if n >= max(2, len(pages) * 0.6)}


def parse_pdf(path: Path) -> list[Section]:
    reader = PdfReader(path)
    if len(reader.pages) > MAX_PAGES:
        raise ValueError(f"{path.name}: {len(reader.pages)} pages > {MAX_PAGES}")
    pages = [
        [line.strip() for line in (page.extract_text() or "").splitlines()]
        for page in reader.pages
    ]
    noise = running_lines(pages)
    sections: list[Section] = []
    heading, lines, start_page = "Introduction", [], 1
    for number, page_lines in enumerate(pages, start=1):
        for line in page_lines:
            if not line or line in noise:
                continue
            if NUMBERED_HEADING.match(line):
                if lines:
                    sections.append(Section(heading, " ".join(lines), start_page))
                heading, lines, start_page = line, [], number
            else:
                lines.append(line)  # joins lines the PDF wrapped mid-sentence
    if lines:
        sections.append(Section(heading, " ".join(lines), start_page))
    return sections


def parse_docx(path: Path) -> list[Section]:
    sections: list[Section] = []
    heading, paragraphs = "Introduction", []
    for paragraph in DocxDocument(str(path)).paragraphs:
        text = paragraph.text.strip()
        style = paragraph.style.name if paragraph.style else ""
        if not text or style == "Title":
            continue
        if style.startswith("Heading"):
            if paragraphs:
                sections.append(Section(heading, " ".join(paragraphs), None))
            heading, paragraphs = text, []
        else:
            paragraphs.append(text)
    if paragraphs:
        sections.append(Section(heading, " ".join(paragraphs), None))
    return sections


PARSERS = {".pdf": parse_pdf, ".docx": parse_docx}


def ingest(
    folder: Path = POLICY_DIR, reserved_ids: set[int] = frozenset()
) -> tuple[list[FileDocument], list[str]]:
    """Parse every manifest entry; return accepted documents and rejection reasons."""
    accepted: list[FileDocument] = []
    rejected: list[str] = []
    seen = set(reserved_ids)
    for raw in json.loads((folder / "manifest.json").read_text()):
        try:
            entry = ManifestEntry(**raw)
            path = folder / entry.file
            if entry.id in seen:
                raise ValueError(f"duplicate document id {entry.id}")
            if not path.is_file():
                raise ValueError("file not found")
            if path.stat().st_size > MAX_BYTES:
                raise ValueError(f"file larger than {MAX_BYTES} bytes")
            sections = PARSERS[path.suffix](path)
            if not sections:
                raise ValueError("no text extracted (scanned PDF? needs OCR)")
        except (ValidationError, ValueError, OSError) as error:
            rejected.append(f"{raw.get('file', raw)}: {error}")
            continue
        seen.add(entry.id)
        accepted.append(
            FileDocument(entry.id, entry.title, entry.department, entry.file, sections)
        )
    return accepted, rejected


def save(documents: list[FileDocument], path: Path = FILE_DOCUMENTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(d) for d in documents], indent=2) + "\n")


def load_file_documents(path: Path = FILE_DOCUMENTS_PATH) -> list[FileDocument]:
    if not path.exists():
        return []  # file ingestion is optional: JSON policies work on their own
    return [
        FileDocument(**{**r, "sections": [Section(**s) for s in r["sections"]]})
        for r in json.loads(path.read_text())
    ]


def main() -> None:
    from enterprise_data_intelligence.rag import load_documents

    reserved = {doc.id for doc in load_documents()}  # never collide with JSON docs
    documents, rejected = ingest(reserved_ids=reserved)
    save(documents)
    for doc in documents:
        pages = {s.page for s in doc.sections if s.page}
        where = f"{len(pages)} pages" if pages else "no fixed pages"
        print(
            f"[{doc.id}] {doc.title} ({doc.department}, {doc.source}): "
            f"{len(doc.sections)} sections, {where}"
        )
    for reason in rejected:
        print(f"rejected {reason}")
    print(f"saved {len(documents)} documents -> {FILE_DOCUMENTS_PATH}")


if __name__ == "__main__":
    main()
