import sqlite3

import numpy as np
import pandas as pd
import pytest

from enterprise_data_intelligence import analytics, synthetic


@pytest.fixture
def frames() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(synthetic.SEED)
    tickets = pd.DataFrame(synthetic.make_tickets(rng))
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"])
    return {
        "tickets": tickets,
        "sales": pd.DataFrame(synthetic.make_sales(rng)),
        "departments": pd.DataFrame(synthetic.DEPARTMENTS),
    }


def test_generator_is_reproducible() -> None:
    first = synthetic.make_tickets(np.random.default_rng(synthetic.SEED))
    second = synthetic.make_tickets(np.random.default_rng(synthetic.SEED))
    assert first == second
    assert len(first) == synthetic.TICKET_COUNT + synthetic.DUPLICATE_ROWS


def test_clean_tickets_removes_duplicates_and_normalizes(frames) -> None:
    cleaned = analytics.clean_tickets(frames["tickets"])
    assert len(cleaned) == synthetic.TICKET_COUNT
    assert cleaned["ticket_id"].is_unique
    assert set(cleaned["channel"]) <= {"email", "chat", "phone"}


def test_open_tickets_have_no_resolution_time(frames) -> None:
    cleaned = analytics.clean_tickets(frames["tickets"])
    assert cleaned.loc[cleaned["status"] == "open", "resolution_hours"].isna().all()


def test_sql_growth_matches_pandas(frames, tmp_path) -> None:
    db_path = tmp_path / "edi.db"
    analytics.write_sqlite(frames, db_path)
    sql = analytics.run_query("monthly_revenue_growth", db_path)
    pandas = analytics.monthly_revenue(frames["sales"])
    assert sql["growth_pct"].iloc[1:].tolist() == pandas["growth_pct"].iloc[1:].tolist()


def test_join_counts_every_ticket(frames, tmp_path) -> None:
    frames["tickets"] = analytics.clean_tickets(frames["tickets"])
    db_path = tmp_path / "edi.db"
    analytics.write_sqlite(frames, db_path)
    result = analytics.run_query("tickets_per_10_employees", db_path)
    assert result["tickets"].sum() == synthetic.TICKET_COUNT


def test_only_named_queries_run_and_connection_is_read_only(frames, tmp_path) -> None:
    db_path = tmp_path / "edi.db"
    analytics.write_sqlite(frames, db_path)
    with pytest.raises(ValueError):
        analytics.run_query("DROP TABLE sales", db_path)
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM sales")
