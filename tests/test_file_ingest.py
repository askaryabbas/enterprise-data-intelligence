import json
from pathlib import Path

import pytest
from fpdf import FPDF

from enterprise_data_intelligence.file_ingest import (
    FileDocument,
    Section,
    ingest,
    load_file_documents,
    parse_docx,
    parse_pdf,
    running_lines,
    save,
)
from enterprise_data_intelligence.rag import (
    Chunk,
    Hit,
    RagAnswer,
    chunk_file_documents,
    citations,
    windows,
)

POLICIES = Path(__file__).resolve().parents[1] / "data/raw/policies"


def test_pdf_sections_have_headings_pages_and_no_running_header() -> None:
    sections = parse_pdf(POLICIES / "travel_and_expense_procedure.pdf")
    assert [s.heading for s in sections][:3] == [
        "1. Purpose and Scope",
        "2. Submitting Expenses",
        "3. Meals and Per Diem",
    ]
    hotels = next(s for s in sections if s.heading == "4. Hotels")
    assert hotels.page == 2 and "$250 per night" in hotels.text
    assert all("Travel and Expense Procedure" not in s.text for s in sections)
    assert "\n" not in hotels.text  # wrapped lines joined


def test_docx_sections_use_heading_styles_and_have_no_pages() -> None:
    sections = parse_docx(POLICIES / "employee_handbook.docx")
    assert len(sections) == 8
    leave = next(s for s in sections if s.heading == "Annual Leave")
    assert leave.page is None and "carried over" in leave.text.lower()


def test_running_lines_need_repetition_across_pages() -> None:
    pages = [["Header", "a"], ["Header", "b"], ["Header", "c"]]
    assert running_lines(pages) == {"Header"}
    assert running_lines([["Header", "a"]]) == set()  # one page: nothing to compare


def write_manifest(folder: Path, entries: list[dict]) -> None:
    (folder / "manifest.json").write_text(json.dumps(entries))


def test_ingest_rejects_bad_entries_and_keeps_good_ones(tmp_path) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 10, "1. Scope")
    pdf.ln()
    pdf.cell(0, 10, "Refunds take 30 days.")
    pdf.output(str(tmp_path / "good.pdf"))
    blank = FPDF()
    blank.add_page()  # like a scanned page: no text layer
    blank.output(str(tmp_path / "scan.pdf"))
    write_manifest(
        tmp_path,
        [
            {"id": 1, "file": "good.pdf", "title": "Good", "department": "Finance"},
            {"id": 1, "file": "good.pdf", "title": "Dup", "department": "Finance"},
            {"id": 2, "file": "../secret.pdf", "title": "Escape", "department": "IT"},
            {"id": 3, "file": "missing.docx", "title": "Gone", "department": "HR"},
            {"id": 4, "file": "good.pdf", "title": "Who", "department": "Legal"},
            {"id": 5, "file": "scan.pdf", "title": "Scan", "department": "IT"},
            {"id": 102, "file": "good.pdf", "title": "Clash", "department": "IT"},
        ],
    )
    accepted, rejected = ingest(tmp_path, reserved_ids={102})
    assert [d.id for d in accepted] == [1]
    assert accepted[0].sections == [Section("1. Scope", "Refunds take 30 days.", 1)]
    reasons = "\n".join(rejected)
    for expected in [
        "duplicate document id 1",
        "../secret.pdf",
        "file not found",
        "department",
        "no text extracted",
        "duplicate document id 102",
    ]:
        assert expected in reasons
    assert len(rejected) == 6


def test_saved_file_documents_round_trip(tmp_path) -> None:
    doc = FileDocument(9, "T", "IT", "t.pdf", [Section("1. A", "text", 3)])
    save([doc], tmp_path / "files.json")
    assert load_file_documents(tmp_path / "files.json") == [doc]
    assert load_file_documents(tmp_path / "absent.json") == []


def test_windows_overlap_and_cover_every_word() -> None:
    words = [str(i) for i in range(10)]
    parts = windows(words, size=4, overlap=1)
    assert parts == [["0", "1", "2", "3"], ["3", "4", "5", "6"], ["6", "7", "8", "9"]]
    assert windows(["a", "b"], size=4, overlap=1) == [["a", "b"]]
    with pytest.raises(ValueError):
        windows(words, size=4, overlap=4)


def test_file_chunks_stay_inside_sections_and_carry_location() -> None:
    long_text = " ".join(f"w{i}" for i in range(200))
    doc = FileDocument(
        7,
        "Travel",
        "Finance",
        "t.pdf",
        [
            Section("4. Hotels", "Up to $250 per night.", 2),
            Section("5. Air", long_text, 3),
        ],
    )
    chunks = chunk_file_documents([doc], max_words=150, overlap=30)
    assert [c.section for c in chunks] == ["4. Hotels", "5. Air", "5. Air"]
    assert chunks[0].text == "Travel > 4. Hotels: Up to $250 per night."
    assert chunks[0].location() == "4. Hotels, p. 2"
    assert chunks[2].text.split(": ", 1)[1].startswith("w120")  # 30-word overlap


def test_citations_pick_best_shown_passage_of_each_cited_document() -> None:
    hits = [
        Hit(Chunk(202, "Travel", "Finance", "meals", "3. Meals", 2), 0.86),
        Hit(Chunk(202, "Travel", "Finance", "air", "5. Air", 3), 0.66),
        Hit(Chunk(101, "Leave", "HR", "leave"), 0.62),  # shown, but not cited
        Hit(Chunk(203, "Security", "IT", "x", "2. Passwords", 1), 0.4),  # not shown
    ]
    result = RagAnswer(answer="$100", source_ids=[202, 203], sufficient=True)
    assert citations(result, hits) == [
        {"doc_id": 202, "title": "Travel", "location": "3. Meals, p. 2"}
    ]
