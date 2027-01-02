# Support Ticket AI System

An AI-powered system for querying support ticket data in natural language and detecting anomalies, built with FastAPI, Streamlit, and an LLM (via Groq's free tier).
Live: https://support-ticket-ai-system-jzqo5mvv4gt5sqwcackhb2.streamlit.app/
## Architecture Overview

- **Data layer**: CSV loaded into a pandas DataFrame at startup (`support_tickets.csv`, 500 rows).
- **NL query layer** (`llm_query.py`): The LLM does NOT answer questions directly from raw data (to avoid hallucinated numbers). Instead, it translates a natural language question into a structured JSON "query spec" (operation, filters, target column, group-by). This spec is validated against an allow-list of columns/operations/operators, then executed deterministically in pandas. The arithmetic is done in code but the LLM can still misread a question so the parsed spec is returned with each result. Month-over-month and time-window calculations live in composed.py.
- **Anomaly detection** (`anomaly.py`): Pure rule-based logic, no LLM involved (deliberate choice — anomaly rules are deterministic and don't need NL understanding):
  - Abnormally long resolution times: `resolution_time_hrs > mean + 2*std` (Resolved tickets only)
  - Unresolved high-priority tickets older than a configurable threshold (default 24h), using the latest timestamp in the dataset as the reference "now" for reproducibility.
- **API layer** (`main.py`): FastAPI with 3 endpoints (see below).
- **UI layer** (`ui.py`): Streamlit app with two tabs — ask a question, or run anomaly detection with an adjustable time threshold.

## Model / Tools Used

- **LLM**: `openai/gpt-oss-120b` via **Groq's free-tier API** (OpenAI-compatible endpoint). Chosen for strong instruction-following (needed for reliable structured JSON output) and Groq's fast, zero-cost inference.
- **Backend**: FastAPI + Uvicorn
- **UI**: Streamlit
- **Data**: pandas

## Handling of Missing Data

The dataset's only nulls are in `resolution_time_hrs` and `customer_rating`, and they occur exactly for tickets with `status` in `{Open, Escalated}` — i.e., tickets that haven't been resolved yet. These are not corrupted/missing values; they are structurally absent. No imputation is performed. Instead:
- Aggregations (average/sum/min/max) automatically drop nulls via `.dropna()`.
- Anomaly detection explicitly filters to resolved tickets before computing resolution-time statistics.
- The null pattern itself is used as a signal (e.g., "unresolved" = `status != Resolved`).

## Setup Instructions

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your_groq_api_key_here"
```

Place `support_tickets.csv` in the project root (or set `DATA_PATH` env var to its location).

## Running the System

```bash
streamlit run ui.py
```

The UI starts the API on port 8000 automatically. On Streamlit Cloud, add `GROQ_API_KEY` under the app's Secrets.

To run only the API:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check, returns row count loaded |
| POST | `/query` | Body: `{"question": "..."}`. Returns spec + computed result |
| GET | `/anomalies?hours=24` | Returns detected anomalies, threshold configurable |

## Example Queries & Outputs

**Query:** "How many critical tickets are unresolved?"
```json
{
  "question": "How many critical tickets are unresolved?",
  "spec": {"operation": "count", "filters": [{"column": "priority", "op": "==", "value": "Critical"}, {"column": "status", "op": "!=", "value": "Resolved"}]},
  "result": {"result": 31}
}
```

**Query:** "What is the average customer rating for Technical category tickets?"
```json
{"result": {"result": 3.74}}
```

**GET /anomalies:**
```json
{"total_anomalies": 97, "anomalies": [{"ticket_id": "TKT-023", "anomaly_type": "abnormally_long_resolution", ...}]}
```

## Composed and time-window queries
- Month-over-month by agent: "agents whose average rating fell from January to March, among agents with more than 10 tickets". By default the threshold applies to each compared month; other readings are shown alongside.
- Open during a window: "tickets open from 10AM to 2PM today". "Today" is the last day in the dataset. Unresolved backlog is reported separately from tickets created in the window.

Both return their assumptions with the answer. Run tests with `pip install pytest && pytest`; check the LLM translation with `python live_check.py`.

## Known Limitations

- Time-window questions are supported but ticket-age questions (e.g. "older than 12 hours") are not; the LLM is instructed to return them as unsupported.
- Month-over-month questions cover per-agent changes only, not any nested question.
- Close time is estimated as created_at + resolution_time_hrs.
- No authentication on the API or the app; add it before any real use.
- Groq free-tier has daily/rate limits; heavy concurrent use may hit them.
  
## What I'd Improve With More Time

- Support ticket-age queries (e.g. "critical tickets open more than 12 hours") end-to-end through the LLM layer.
- Add caching for repeated identical questions.
- Extend the tests to cover more edge cases and the LLM translation step.
- Containerize with Docker for guaranteed single-command startup across environments.
