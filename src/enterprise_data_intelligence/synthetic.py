"""Generate reproducible synthetic business data for EDI analytics and ML."""

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from enterprise_data_intelligence.config import RAW_DIR

SEED = 42
TICKET_COUNT = 240
DUPLICATE_ROWS = 3

TEMPLATES = {
    "Finance": [
        "I was charged twice for my order",
        "My refund has not arrived yet",
        "The invoice amount is wrong",
        "When will my expense reimbursement be paid",
        "I need a copy of last month's invoice",
        "My payment failed but money was deducted",
    ],
    "HR": [
        "How do I apply for annual leave",
        "My payslip is missing this month",
        "When is the new employee orientation",
        "I have a question about parental leave",
        "How many remote work days am I allowed",
        "Please update my bank details for salary",
    ],
    "IT": [
        "I cannot log in because the MFA code fails",
        "My laptop is very slow",
        "The VPN is not connecting from home",
        "I need a password reset",
        "Outlook keeps crashing on startup",
        "Please install Python on my workstation",
    ],
}
PREFIXES = ["", "Hi, ", "Hello team, ", "Urgent: ", "Quick question: "]
SUFFIXES = ["", ".", " please help.", " Thanks.", " since yesterday."]
CHANNELS = [
    "email",
    "chat",
    "phone",
    " Email",
    "CHAT ",
]  # last two are dirty on purpose
PRIORITY_HOURS = {"low": 48.0, "medium": 24.0, "high": 6.0}

DEPARTMENTS = [
    {"department": "Finance", "head_count": 40, "monthly_budget": 120000},
    {"department": "HR", "head_count": 25, "monthly_budget": 80000},
    {"department": "IT", "head_count": 35, "monthly_budget": 150000},
]
REGIONS = {"North": 52000, "South": 41000, "East": 47000, "West": 38000}
MONTHS = 6


def make_tickets(rng: np.random.Generator) -> list[dict]:
    start = date(2026, 1, 1)
    rows = []
    for ticket_id in range(1, TICKET_COUNT + 1):
        department = str(rng.choice(list(TEMPLATES)))
        text = (
            str(rng.choice(PREFIXES))
            + str(rng.choice(TEMPLATES[department]))
            + str(rng.choice(SUFFIXES))
        )
        priority = str(rng.choice(list(PRIORITY_HOURS), p=[0.5, 0.35, 0.15]))
        status = "open" if rng.random() < 0.15 else "closed"
        hours = rng.gamma(2.0, PRIORITY_HOURS[priority] / 2.0)
        rows.append(
            {
                "ticket_id": ticket_id,
                "created_at": (
                    start + timedelta(days=int(rng.integers(0, 181)))
                ).isoformat(),
                "department": department,
                "priority": priority,
                "channel": str(rng.choice(CHANNELS)),
                "status": status,
                "resolution_hours": "" if status == "open" else round(float(hours), 1),
                "text": text,
            }
        )
    rows.extend(rows[i] for i in rng.choice(len(rows), DUPLICATE_ROWS, replace=False))
    return rows


def make_sales(rng: np.random.Generator) -> list[dict]:
    rows = []
    for region, base in REGIONS.items():
        for month in range(1, MONTHS + 1):
            revenue = base * (1 + 0.03 * month) * rng.normal(1.0, 0.05)
            rows.append(
                {
                    "month": f"2026-{month:02d}",
                    "region": region,
                    "revenue": round(float(revenue), 2),
                    "units": int(revenue / rng.uniform(90, 110)),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "tickets.csv": make_tickets(rng),
        "sales.csv": make_sales(rng),
        "departments.csv": DEPARTMENTS,
    }
    for name, rows in outputs.items():
        write_csv(RAW_DIR / name, rows)
        print(f"Wrote {len(rows):>3} rows -> {RAW_DIR / name}")


if __name__ == "__main__":
    main()
