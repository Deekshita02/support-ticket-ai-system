"""Run the real LLM on sample questions. Needs GROQ_API_KEY."""
import json
from llm_query import answer_question
from main import df

for q in [
    "Agents whose average rating fell from January to March, among agents with more than 10 tickets",
    "Agents whose average rating fell from March to June, among agents with greater than 10 tickets",
    "No. of tickets open during the outage window today, from 10AM to 2PM",
    "How many critical tickets were open between 10:00 and 14:00 on 15 March 2024?",
    "Average customer rating per agent",
    "How many tickets are older than 12 hours?",
]:
    print(q, json.dumps(answer_question(df, q), indent=2, default=str), sep="\n")
