"""Clean EDI business data with Pandas, load it into SQLite and query it with SQL."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from enterprise_data_intelligence.config import PROCESSED_DIR, RAW_DIR

DB_PATH = PROCESSED_DIR / "edi.db"

QUERIES = {
    "ticket_resolution_by_priority": """
        SELECT priority,
               COUNT(*) AS closed_tickets,
               ROUND(AVG(resolution_hours), 1) AS avg_hours
        FROM tickets
        WHERE status = 'closed'
        GROUP BY priority
        ORDER BY avg_hours
    """,
    "open_tickets_by_department": """
        SELECT department, COUNT(*) AS open_tickets
        FROM tickets
        WHERE status = 'open'
        GROUP BY department
        ORDER BY open_tickets DESC
    """,
    "tickets_per_10_employees": """
        SELECT d.department,
               COUNT(t.ticket_id) AS tickets,
               d.head_count,
               ROUND(COUNT(t.ticket_id) * 10.0 / d.head_count, 1) AS per_10_employees
        FROM departments AS d
        LEFT JOIN tickets AS t ON t.department = d.department
        GROUP BY d.department, d.head_count
        ORDER BY per_10_employees DESC
    """,
    "monthly_revenue_growth": """
        WITH monthly AS (
            SELECT month, SUM(revenue) AS revenue
            FROM sales
            GROUP BY month
        )
        SELECT month,
               ROUND(revenue, 2) AS revenue,
               ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
                     / LAG(revenue) OVER (ORDER BY month), 1) AS growth_pct
        FROM monthly
        ORDER BY month
    """,
}


def load_raw(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    return {
        "tickets": pd.read_csv(raw_dir / "tickets.csv", parse_dates=["created_at"]),
        "sales": pd.read_csv(raw_dir / "sales.csv"),
        "departments": pd.read_csv(raw_dir / "departments.csv"),
    }


def clean_tickets(tickets: pd.DataFrame) -> pd.DataFrame:
    cleaned = tickets.drop_duplicates(subset="ticket_id", keep="first").copy()
    cleaned["channel"] = cleaned["channel"].str.strip().str.lower()
    cleaned["text"] = cleaned["text"].str.strip()
    return cleaned.reset_index(drop=True)


def ticket_summary(tickets: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    closed = tickets[tickets["status"] == "closed"]
    return {
        "by_department": tickets["department"].value_counts().sort_index(),
        "by_channel": tickets["channel"].value_counts().sort_index(),
        "resolution_by_priority": closed.groupby("priority")["resolution_hours"]
        .agg(["count", "mean", "median"])
        .round(1),
        "open_by_department": tickets[tickets["status"] == "open"]
        .groupby("department")
        .size(),
    }


def monthly_revenue(sales: pd.DataFrame) -> pd.DataFrame:
    monthly = sales.groupby("month", as_index=False)["revenue"].sum()
    monthly["growth_pct"] = (monthly["revenue"].pct_change() * 100).round(1)
    return monthly


def write_sqlite(frames: dict[str, pd.DataFrame], db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        for name, frame in frames.items():
            frame.to_sql(name, conn, if_exists="replace", index=False)


def run_query(name: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    if name not in QUERIES:
        raise ValueError(f"Unknown query: {name}")
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        return pd.read_sql_query(QUERIES[name], conn)


Month = Annotated[str, Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]
GROUP_COLUMNS = {  # identifiers come only from this mapping, never from input text
    "department": "department",
    "priority": "priority",
    "channel": "channel",
    "status": "status",
    "month": "substr(created_at, 1, 7)",
}
MAX_ROWS = 50


class NotAuthorized(ValueError):
    """The caller's API key does not cover the requested department."""


class TicketQuery(BaseModel):
    """Filters on support tickets. Every field is a closed choice or a validated month,
    so the model can shape a query but never write SQL."""

    model_config = ConfigDict(extra="forbid")

    department: Literal["HR", "Finance", "IT"] | None = None
    priority: Literal["low", "medium", "high"] | None = None
    channel: Literal["email", "chat", "phone"] | None = None
    status: Literal["open", "closed"] | None = None
    month: Month | None = Field(None, description="One month only, YYYY-MM")
    start_month: Month | None = Field(None, description="Range start, YYYY-MM")
    end_month: Month | None = Field(None, description="Range end, YYYY-MM")
    group_by: Literal["department", "priority", "channel", "status", "month"] | None = (
        None
    )

    @model_validator(mode="after")
    def months_in_order(self) -> "TicketQuery":
        if self.month and (self.start_month or self.end_month):
            raise ValueError("use month or start_month/end_month, not both")
        if self.start_month and self.end_month and self.start_month > self.end_month:
            raise ValueError("start_month must not be after end_month")
        return self


def ticket_sql(
    query: TicketQuery, departments: frozenset[str] | None = None
) -> tuple[str, list[str]]:
    """Builds parameterized SQL. departments is the caller's scope (None = all)."""
    if departments is not None and query.department not in (None, *departments):
        raise NotAuthorized(f"not authorized for department {query.department}")
    conditions, params = [], []
    for column in ("department", "priority", "channel", "status"):
        if (value := getattr(query, column)) is not None:
            conditions.append(f"{column} = ?")
            params.append(value)
    if query.department is None and departments is not None:
        scope = sorted(departments)
        conditions.append(f"department IN ({', '.join('?' * len(scope))})")
        params.extend(scope)
    if query.month:
        conditions.append("substr(created_at, 1, 7) = ?")
        params.append(query.month)
    if query.start_month:
        conditions.append("substr(created_at, 1, 7) >= ?")
        params.append(query.start_month)
    if query.end_month:
        conditions.append("substr(created_at, 1, 7) <= ?")
        params.append(query.end_month)
    group = GROUP_COLUMNS[query.group_by] if query.group_by else None
    select = f"{group} AS {query.group_by}, " if group else ""
    sql = (
        f"SELECT {select}COUNT(*) AS tickets, "
        "ROUND(AVG(resolution_hours), 1) AS avg_resolution_hours FROM tickets"
    )
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    if group:
        sql += f" GROUP BY {group} ORDER BY {group}"
    return sql + f" LIMIT {MAX_ROWS}", params


def query_tickets(
    query: TicketQuery,
    db_path: Path = DB_PATH,
    departments: frozenset[str] | None = None,
) -> dict:
    if not db_path.exists():
        raise ValueError("analytics database missing; run `uv run edi-analytics` first")
    sql, params = ticket_sql(query, departments)
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        frame = pd.read_sql_query(sql, conn, params=params)
    rows = frame.astype(object).where(frame.notna(), None).to_dict(orient="records")
    filters = query.model_dump(exclude_none=True, exclude={"group_by"})
    scope = sorted(departments) if departments is not None else "all"
    return {
        "filters": filters,
        "group_by": query.group_by,
        "scope": scope,
        "rows": rows,
    }


def main() -> None:
    frames = load_raw()
    raw_count = len(frames["tickets"])
    frames["tickets"] = clean_tickets(frames["tickets"])
    print(
        f"Tickets: {raw_count} raw -> {len(frames['tickets'])} after removing duplicates"
    )

    for title, table in ticket_summary(frames["tickets"]).items():
        print(f"\n== {title} ==\n{table.to_string()}")
    print(
        f"\n== monthly_revenue (Pandas) ==\n{monthly_revenue(frames['sales']).to_string()}"
    )

    write_sqlite(frames)
    print(f"\nSQLite database: {DB_PATH}")
    for name in QUERIES:
        print(f"\n== {name} (SQL) ==\n{run_query(name).to_string(index=False)}")


if __name__ == "__main__":
    main()
