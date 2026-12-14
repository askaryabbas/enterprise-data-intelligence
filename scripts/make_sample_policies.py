"""Generate the synthetic multi-page policy files in data/raw/policies/.

Run once; the outputs are committed. Uses fpdf2 (dev dependency) for PDFs and
python-docx for DOCX. All content is invented for this project.

    uv run python scripts/make_sample_policies.py
"""

import json
from pathlib import Path

from docx import Document as DocxDocument
from fpdf import FPDF

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "policies"

Sections = list[tuple[str, list[str]]]  # (heading, paragraphs)

HANDBOOK: Sections = [
    (
        "Welcome and Scope",
        [
            "This handbook explains the day-to-day employment rules for all permanent "
            "employees. Contractors follow the terms of their own agreements.",
            "Where this handbook and a signed employment contract differ, the contract "
            "applies. HR publishes updates on the intranet and announces them by email.",
        ],
    ),
    (
        "Probation Period",
        [
            "Every new employee starts with a probation period of 90 days. The manager "
            "holds a probation check-in at day 60 to confirm expectations and agree any "
            "support that is needed.",
            "Probation can be extended once, by up to 30 days, with written notice. "
            "Employees must complete orientation during their first week.",
        ],
    ),
    (
        "Annual Leave",
        [
            "Employees receive 20 paid leave days each calendar year. Leave is requested "
            "in the HR portal at least two weeks in advance for periods longer than three "
            "days.",
            "Up to 5 unused leave days may be carried over into the next year. Carried "
            "over days must be used by March 31, otherwise they expire.",
        ],
    ),
    (
        "Parental Leave",
        [
            "Employees receive 12 weeks of paid parental leave after the birth or adoption "
            "of a child. The leave can be taken in one block or in two blocks within 12 "
            "months of the birth or adoption.",
            "Employees should tell HR at least 8 weeks before the expected start of "
            "parental leave so cover can be arranged.",
        ],
    ),
    (
        "Remote Work",
        [
            "Employees may work remotely two days per week. The remote days are agreed "
            "with the manager and recorded in the team calendar.",
            "Employees who work remotely receive a home internet allowance of $40 per "
            "month, paid with salary.",
        ],
    ),
    (
        "Learning and Development",
        [
            "Each employee has a training budget of $1,500 per year for courses, books "
            "and conferences. The manager approves spending before the employee books.",
            "Certification exam fees are reimbursed after the employee passes the exam. "
            "Unused training budget does not carry over to the next year.",
        ],
    ),
    (
        "Employee Referrals",
        [
            "Employees who refer a candidate who is hired receive a referral bonus of "
            "$2,000. The bonus is paid after the new hire completes probation.",
            "Managers cannot receive a referral bonus for hires into their own team.",
        ],
    ),
    (
        "Resignation and Notice",
        [
            "Employees who resign give 4 weeks of written notice. During probation the "
            "notice period is 2 weeks.",
            "All company equipment, badges and documents are returned on the last working "
            "day. Final pay includes any unused leave days for the current year.",
        ],
    ),
]

TRAVEL: Sections = [
    (
        "1. Purpose and Scope",
        [
            "This procedure explains how employees claim business travel and other work "
            "expenses. It applies to all employees and to contractors who are approved to "
            "travel for the company.",
            "Expenses must be necessary for business, reasonable in cost, and supported "
            "by evidence. Personal costs are never reimbursed.",
        ],
    ),
    (
        "2. Submitting Expenses",
        [
            "Expenses must be submitted within 15 days of the date they were incurred, "
            "using the finance portal. Late claims need a written explanation.",
            "An itemized receipt is required for every expense over $25. Card slips that "
            "show only the total are not accepted as receipts.",
        ],
    ),
    (
        "3. Meals and Per Diem",
        [
            "The daily meal allowance is $75 for domestic travel and $100 for "
            "international travel. The allowance covers breakfast, lunch, dinner and tips.",
            "Alcohol is not reimbursable. Client meals are claimed separately and must "
            "list the names of the attendees.",
        ],
    ),
    (
        "4. Hotels",
        [
            "Hotel costs are reimbursed up to $250 per night in standard cities and up to "
            "$350 per night in high-cost cities: New York, London and San Francisco.",
            "Room upgrades, minibar charges and in-room entertainment are personal costs.",
        ],
    ),
    (
        "5. Air Travel",
        [
            "Employees fly economy class for flights shorter than 6 hours. Premium "
            "economy is allowed for flights of 6 hours or longer.",
            "Checked baggage is reimbursed for trips longer than two nights.",
        ],
    ),
    (
        "6. Mileage",
        [
            "Employees who drive their personal car for business are reimbursed $0.67 per "
            "mile. Commuting between home and the usual office is not business mileage.",
            "Parking and tolls are reimbursed with receipts.",
        ],
    ),
    (
        "7. Corporate Cards",
        [
            "Corporate cards are issued to employees who travel more than 4 times a year. "
            "Card statements must be reconciled in the finance portal by the 5th business "
            "day of the following month.",
            "Personal purchases on a corporate card must be repaid within 10 days.",
        ],
    ),
    (
        "8. Approvals",
        [
            "Expenses up to $1,000 are approved by the employee's manager. Expenses over "
            "$1,000 also need approval from a director.",
            "Finance may audit any claim and request further evidence.",
        ],
    ),
]

SECURITY: Sections = [
    (
        "1. Purpose",
        [
            "This standard sets the minimum security rules for company accounts, devices "
            "and data. It applies to every employee, contractor and system administrator.",
        ],
    ),
    (
        "2. Accounts and Passwords",
        [
            "Passwords must be at least 14 characters long. Passphrases made of several "
            "words are encouraged. The last 5 passwords cannot be reused.",
            "Multi-factor authentication is mandatory for every company account. Shared "
            "accounts are not allowed unless IT security approves an exception.",
        ],
    ),
    (
        "3. Devices",
        [
            "All company laptops use full-disk encryption. Screens lock automatically "
            "after 5 minutes without activity.",
            "Personal phones may access company email only through the managed mail app, "
            "which can be wiped remotely.",
        ],
    ),
    (
        "4. Data Classification",
        [
            "Company data has four levels: Public, Internal, Confidential and Restricted. "
            "The data owner sets the level when the data is created.",
            "Restricted data must never be stored on removable media or sent to personal "
            "email accounts.",
        ],
    ),
    (
        "5. Removable Media",
        [
            "USB storage devices are disabled by default on company laptops. IT security "
            "can approve an exception for up to 30 days.",
        ],
    ),
    (
        "6. Incident Reporting",
        [
            "Suspected phishing, malware and lost or stolen devices must be reported to "
            "the security desk within 1 hour of discovery.",
            "Lost devices are wiped remotely as soon as they are reported. Employees must "
            "not try to investigate an incident themselves.",
        ],
    ),
    (
        "7. Software Installation",
        [
            "Software may only be installed from the company software catalog. Requests "
            "for software that is not in the catalog are handled within 2 business days.",
        ],
    ),
    (
        "8. Access Checks",
        [
            "Managers confirm their team's access to systems every quarter. Access that is "
            "no longer needed is removed within 5 business days.",
        ],
    ),
]

MANIFEST = [
    {
        "id": 201,
        "file": "employee_handbook.docx",
        "title": "Employee Handbook",
        "department": "HR",
    },
    {
        "id": 202,
        "file": "travel_and_expense_procedure.pdf",
        "title": "Travel and Expense Procedure",
        "department": "Finance",
    },
    {
        "id": 203,
        "file": "information_security_standard.pdf",
        "title": "Information Security Standard",
        "department": "IT",
    },
]


def write_docx(path: Path, title: str, sections: Sections) -> None:
    doc = DocxDocument()
    doc.add_heading(title, level=0)
    for heading, paragraphs in sections:
        doc.add_heading(heading, level=1)
        for text in paragraphs:
            doc.add_paragraph(text)
    doc.save(path)


def write_pdf(path: Path, title: str, sections: Sections, per_page: int = 2) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    for number, (heading, paragraphs) in enumerate(sections):
        if number % per_page == 0:  # a few sections per page: facts land on pages 1-4
            pdf.add_page()
            pdf.set_font("Helvetica", "I", 9)
            pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 10, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        for text in paragraphs:
            pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
    pdf.output(str(path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_docx(OUT / "employee_handbook.docx", "Employee Handbook", HANDBOOK)
    write_pdf(
        OUT / "travel_and_expense_procedure.pdf", "Travel and Expense Procedure", TRAVEL
    )
    write_pdf(
        OUT / "information_security_standard.pdf",
        "Information Security Standard",
        SECURITY,
    )
    (OUT / "manifest.json").write_text(json.dumps(MANIFEST, indent=2) + "\n")
    for entry in MANIFEST:
        print(f"wrote {entry['file']}")


if __name__ == "__main__":
    main()
