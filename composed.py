"""Composed and time-window queries.

The LLM only extracts parameters. All dates, thresholds and arithmetic are
handled here, and every answer carries the assumptions used to compute it.
"""
import calendar
import re

import pandas as pd

METRICS = {"customer_rating", "response_time_hrs", "resolution_time_hrs"}
SCOPES = {
    "each_month": "more than N tickets in EACH of the two months",
    "both_months": "more than N tickets across the two months combined",
    "all_time": "more than N tickets in the whole dataset",
}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate_change(spec):
    if spec.get("metric") not in METRICS:
        return f"Unsupported metric: {spec.get('metric')}"
    if spec.get("direction") not in ("fell", "rose"):
        return "direction must be 'fell' or 'rose'."
    for key in ("start_month", "end_month"):
        if not _is_int(spec.get(key)) or not 1 <= spec[key] <= 12:
            return f"{key} must be a month number from 1 to 12."
    if spec["start_month"] >= spec["end_month"]:
        return "start_month must be earlier than end_month."
    year = spec.get("year")
    if year is not None and not _is_int(year):
        return "year must be a number or null."
    minimum = spec.get("min_tickets")
    if minimum is not None and (not _is_int(minimum) or minimum < 0):
        return "min_tickets must be a non-negative whole number or null."
    if spec.get("ticket_scope") not in (None, *SCOPES):
        return f"Unsupported ticket_scope: {spec.get('ticket_scope')}"
    if spec.get("filters") or spec.get("group_by"):
        return "Extra filters or grouping are not supported for month-over-month questions yet."
    return None


def validate_window(spec):
    for key in ("start_time", "end_time"):
        value = spec.get(key)
        if not isinstance(value, str) or not TIME_RE.match(value):
            return f"{key} must be HH:MM (24-hour)."
    if spec["start_time"] >= spec["end_time"]:
        return "start_time must be before end_time (windows crossing midnight are not supported)."
    date = spec.get("date")
    if date is not None:
        if not isinstance(date, str) or not DATE_RE.match(date):
            return "date must be YYYY-MM-DD or null."
        try:
            pd.to_datetime(date, format="%Y-%m-%d")
        except (ValueError, TypeError):
            return "date must be YYYY-MM-DD or null."
    if spec.get("group_by"):
        return "Grouping is not supported for time-window questions yet."
    return None


def restates_open(f):
    if f.get("column") != "status":
        return False
    op, value = f.get("op"), str(f.get("value")).lower()
    return (op == "==" and value == "open") or (op == "!=" and value == "resolved")


def agent_metric_change(data, spec):
    metric, direction = spec["metric"], spec["direction"]
    start, end = spec["start_month"], spec["end_month"]
    years = sorted(data["created_at"].dt.year.unique())
    year = spec.get("year") or int(years[-1])
    in_year = data[data["created_at"].dt.year == year]

    available = sorted(int(m) for m in in_year["created_at"].dt.month.unique())
    missing = [calendar.month_name[m] for m in (start, end) if m not in available]
    if missing:
        first, last = data["created_at"].min(), data["created_at"].max()
        return {"error": (f"No data for {' and '.join(missing)} {year}. "
                          f"Tickets run from {first:%d %b %Y} to {last:%d %b %Y}.")}

    month = in_year["created_at"].dt.month
    a, b = in_year[month == start], in_year[month == end]
    table = pd.DataFrame({
        "start_tickets": a.groupby("agent_id").size(),
        "end_tickets": b.groupby("agent_id").size(),
        "start_avg": a.groupby("agent_id")[metric].mean(),
        "end_avg": b.groupby("agent_id")[metric].mean(),
        "start_values": a.groupby("agent_id")[metric].count(),
        "end_values": b.groupby("agent_id")[metric].count(),
        "all_tickets": data.groupby("agent_id").size(),
    }).dropna(subset=["start_avg", "end_avg"])

    change = table["end_avg"] - table["start_avg"]
    moved = table[change < 0] if direction == "fell" else table[change > 0]

    minimum = spec.get("min_tickets")

    def qualifying(scope):
        if minimum is None:
            return moved
        if scope == "each_month":
            mask = (moved["start_tickets"] > minimum) & (moved["end_tickets"] > minimum)
        elif scope == "both_months":
            mask = moved["start_tickets"] + moved["end_tickets"] > minimum
        else:
            mask = moved["all_tickets"] > minimum
        return moved[mask]

    scope = spec.get("ticket_scope") or "each_month"
    rows = [{
        "agent_id": agent,
        "start_avg": round(float(r["start_avg"]), 2),
        "end_avg": round(float(r["end_avg"]), 2),
        "start_tickets": int(r["start_tickets"]),
        "end_tickets": int(r["end_tickets"]),
        "start_values": int(r["start_values"]),
        "end_values": int(r["end_values"]),
    } for agent, r in qualifying(scope).iterrows()]

    assumptions = [
        f"Compares {calendar.month_name[start]} {year} with {calendar.month_name[end]} {year} only; months in between are ignored.",
        "A ticket belongs to the month it was created.",
        f"Averages of {metric} use only tickets that have a value (start_values / end_values).",
    ]
    result = {"result": rows, "assumptions": assumptions}
    if minimum is not None:
        assumptions.append(f"Ticket threshold read as {SCOPES[scope]} (N = {minimum}).")
        result["alternatives"] = {
            SCOPES[s]: list(qualifying(s).index) for s in SCOPES if s != scope
        }
    return result


def open_in_window(data, spec):
    """data may already be filtered; reference_date is set by the caller."""
    date = pd.to_datetime(spec.get("date") or spec["reference_date"]).normalize()
    start = date + pd.Timedelta(spec["start_time"] + ":00")
    end = date + pd.Timedelta(spec["end_time"] + ":00")

    closed_at = data["created_at"] + pd.to_timedelta(data["resolution_time_hrs"], unit="h")
    resolved = data["status"] == "Resolved"
    unknown = resolved & closed_at.isna()
    created_before_end = data["created_at"] < end
    closes_after_start = closed_at > start

    was_open = created_before_end & ((resolved & closes_after_start) | ~resolved)
    created_in_window = (data["created_at"] >= start) & created_before_end

    assumptions = [
        f"Window is {start:%d %b %Y %H:%M} to {end:%H:%M}; the end time is excluded.",
        "Open means created before the window ended and not resolved before it started.",
        "Close time is estimated as created_at + resolution_time_hrs.",
        "Tickets now Open or Escalated are treated as never closed.",
        "Timestamps are compared as recorded (no time zone in the data).",
    ]
    if spec.get("date") is None:
        assumptions.insert(0, f"'Today' is taken as {date:%d %b %Y}, the last day in the dataset.")
    if unknown.any():
        assumptions.append(f"{int(unknown.sum())} resolved tickets lack a resolution time and are excluded.")

    return {
        "result": int(was_open.sum()),
        "breakdown": {
            "resolved_later_so_open_during_window": int((was_open & resolved).sum()),
            "still_unresolved_in_data": int((was_open & ~resolved).sum()),
            "created_inside_window": int(created_in_window.sum()),
        },
        "assumptions": assumptions,
    }
