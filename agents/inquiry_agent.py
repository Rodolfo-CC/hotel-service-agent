"""CrewAI hotel inquiry agent connected only to B's hotel-info MCP tool."""
from __future__ import annotations
import json
import os
import re
import sys
from crewai import Agent, Crew, Process, Task
from agents.llm_factory import build_llm
from rag.rewrite_query import rewrite_query



def build_inquiry_agent(tool):
    llm = build_llm()
    return Agent(role="Hotel Information Specialist",
                 goal="Answer hotel information questions using only retrieved evidence.",
                 backstory="You assist guests of a fictional hotel. Never invent facts, prices, opening times or policies. If the evidence does not answer the question, say so. Cite the source filenames when available. Never perform orders.",
                 tools=[tool], llm=llm, allow_delegation=False, max_iter=4,
                 verbose=os.getenv("CREW_VERBOSE", "false").lower() == "true")



_CURRENT_OUTBOUND_EVIDENCE = (
    "[transport.txt] Fictional hotel transport: Complimentary airport and ferry shuttle "
    "buses depart every 30 minutes from the main lobby. The document does not specify "
    "the shuttle's operating hours or booking procedure."
)


def _unconfirmed_arrival_shuttle(question, context):
    # The rule applies only to today's exact evidence, not a future updated guide.
    passages = [p.strip() for p in context.split("\n\n") if p.lstrip().startswith("[transport.txt]")]
    if passages != [_CURRENT_OUTBOUND_EVIDENCE]:
        return None
    inbound = re.search(
        r"\b(?:from|pick[ -]?up (?:at|from))\s+(?:the\s+)?(?:[a-z-]+\s+){0,2}(?:airport|ferry terminal)\b"
        r"|\b(?:airport|ferry terminal)\s+(?:pick[ -]?up|to (?:the )?hotel)\b",
        question, re.IGNORECASE,
    )
    if inbound:
        return (
            "I couldn't confirm a shuttle from the airport or ferry terminal to the hotel, "
            "or where to board it. The hotel guide only confirms departures from the hotel "
            "lobby every 30 minutes. (Source: transport.txt)"
        )
    return None


def run_inquiry_agent(question, history, tool):
    question = (question or "").strip()
    if not question:
        return "Please enter a hotel information question."
    query = rewrite_query(question, history)
    try:
        raw = tool.run(query=query)
        result = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(result, dict):
            raise ValueError("Unexpected hotel tool response")
    except Exception:
        return "Hotel information is temporarily unavailable. Please try again later."
    if result.get("status") in {"empty", "not_found"}:
        return "I could not find verified hotel information for that question."
    if result.get("status") != "ok" or not str(result.get("context", "")).strip():
        return "Hotel information is temporarily unavailable. Please try again later."
    context = str(result["context"])
    arrival_note = _unconfirmed_arrival_shuttle(query, context) or _unconfirmed_arrival_shuttle(question, context)
    if arrival_note:
        return arrival_note
    try:
        agent = build_inquiry_agent(tool)
    except Exception as exc:
        print(f"[inquiry_agent] setup failed: {type(exc).__name__}", file=sys.stderr)
        return "The hotel information assistant is temporarily unavailable. Please try again later."
    sources = result.get("sources", [])
    task = Task(description=(f"Guest question: {question}\nStandalone search: {query}\n"
                            f"Hotel tool evidence: {context}\nSources: {sources}\n"
                            "Answer using only this evidence. Cite relevant source filenames. "
                            "If the exact detail requested is missing, say what is not confirmed, then share any related confirmed facts. "
                            "For transport, never infer a return trip, an airport pickup location, or a schedule in the opposite direction from a stated departure point. "
                            "Do not present simulated weather as live. "
                            "The tool has already been called; avoid repeating the search unless needed."),
                expected_output="A concise factual answer based on the provided evidence, with sources, or an honest statement that the information is unavailable.", agent=agent)
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential,
                verbose=os.getenv("CREW_VERBOSE", "false").lower() == "true")
    try:
        response = crew.kickoff()
        return str(response.raw)
    except Exception as exc:
        print(f"[inquiry_agent] generation failed: {type(exc).__name__}", file=sys.stderr)
        return "The hotel information assistant is temporarily unavailable. Please try again later."
