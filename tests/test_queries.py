import pandas as pd
import pytest

from llm_query import execute_spec, validate_spec


def make(rows):
    cols = ["ticket_id", "created_at", "category", "priority", "status",
            "response_time_hrs", "resolution_time_hrs", "agent_id",
            "customer_rating", "issue_summary"]
    df = pd.DataFrame(rows, columns=cols)
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def ticket(i, created, agent="A", rating=None, resolution=None, status=None, category="General"):
    status = status or ("Resolved" if resolution is not None else "Open")
    return [f"T{i}", created, category, "Low", status, 1.0, resolution, agent, rating, "x"]


def change(**kw):
    return {"operation": "agent_metric_change", "metric": "customer_rating", "direction": "fell",
            "start_month": 1, "end_month": 3, **kw}


def window(**kw):
    return {"operation": "open_in_window", "start_time": "10:00", "end_time": "14:00", **kw}


# A: Jan ratings 5,5 (avg 5.0), Mar 3,3 (3.0) -> fell, 2 tickets each month
# B: Jan 4 (4.0), Mar 2,2,2 (2.0)             -> fell, only 1 ticket in Jan
# C: Jan 2 (2.0), Mar 5 (5.0)                 -> rose
RATINGS = make([ticket(i, d, a, r, 1.0) for i, (d, a, r) in enumerate([
    ("2024-01-05", "A", 5), ("2024-01-06", "A", 5), ("2024-03-05", "A", 3), ("2024-03-06", "A", 3),
    ("2024-01-05", "B", 4), ("2024-03-05", "B", 2), ("2024-03-06", "B", 2), ("2024-03-07", "B", 2),
    ("2024-01-05", "C", 2), ("2024-03-05", "C", 5),
])])


def agents(result):
    return [r["agent_id"] for r in result["result"]]


def test_fell_without_threshold():
    assert agents(execute_spec(RATINGS, change())) == ["A", "B"]


def test_threshold_readings_differ():
    result = execute_spec(RATINGS, change(min_tickets=1))
    assert agents(result) == ["A"]  # B has only 1 January ticket
    assert list(result["alternatives"].values()) == [["A", "B"], ["A", "B"]]


def test_threshold_is_strictly_greater_than():
    assert agents(execute_spec(RATINGS, change(min_tickets=2))) == []


def test_month_outside_data_is_an_error():
    result = execute_spec(RATINGS, change(start_month=3, end_month=6))
    assert "No data for June 2024" in result["error"]


# Window 10:00-14:00 on 30 Mar
WINDOW = make([
    ticket(1, "2024-03-29 09:00", resolution=25.0),  # closes 10:00 exactly -> not open
    ticket(2, "2024-03-29 09:00", resolution=26.0),  # closes 11:00 -> open
    ticket(3, "2024-03-30 12:00", resolution=0.5),   # opens and closes inside -> open
    ticket(4, "2024-03-30 14:00", resolution=1.0),   # created at window end -> not open
    ticket(5, "2024-03-01 09:00", category="Billing"),  # unresolved backlog -> open
    ticket(6, "2024-03-30 18:00"),                   # created after window -> not open
])


def test_window_boundaries():
    result = execute_spec(WINDOW, window())
    assert result["result"] == 3  # tickets 2, 3, 5
    assert result["breakdown"] == {"resolved_later_so_open_during_window": 2,
                                   "still_unresolved_in_data": 1,
                                   "created_inside_window": 1}


def test_today_ignores_filters():
    billing = [{"column": "category", "op": "==", "value": "Billing"}]
    result = execute_spec(WINDOW, window(filters=billing))
    assert result["result"] == 1
    assert "30 Mar 2024" in result["assumptions"][0]


def test_grouped_average():
    spec = {"operation": "average", "target_column": "customer_rating", "group_by": "agent_id"}
    # A = (5+5+3+3)/4, B = (4+2+2+2)/4, C = (2+5)/2
    assert execute_spec(RATINGS, spec)["result"] == {"A": 4.0, "B": 2.5, "C": 3.5}


@pytest.mark.parametrize("spec", [
    change(start_month="March"), change(metric="ticket_id"), change(start_month=3, end_month=1),
    window(start_time="10AM"), window(start_time="15:00"), window(date="today"),
    {"operation": "unsupported", "reason": "age filter"},
])
def test_bad_specs_are_rejected(spec):
    ok, error = validate_spec(spec)
    assert not ok and error


@pytest.fixture(scope="module")
def real():
    return pd.read_csv("support_tickets.csv", parse_dates=["created_at"])


def test_real_data_rating_change(real):
    result = execute_spec(real, change(min_tickets=10))
    assert agents(result) == ["AGT-08", "AGT-11", "AGT-12"]
    assert len(list(result["alternatives"].values())[1]) == 6


def test_real_data_window(real):
    result = execute_spec(real, window())
    assert result["result"] == 177
    assert result["breakdown"]["still_unresolved_in_data"] == 171


@pytest.mark.parametrize("op, value", [("==", "Open"), ("!=", "Resolved")])
def test_status_filter_does_not_change_open_during_window(op, value):
    spec = window(filters=[{"column": "status", "op": op, "value": value}])
    assert execute_spec(WINDOW, spec)["result"] == 3
