# Member A: Hotel information and RAG

Member A implements the inquiry path for the fictional hotel. The group repository retains Member C's live weather, order service, and web UI.

## Files owned by Member A

- `data/documents/*.txt`: five fictional, sourced hotel documents, based on B's temporary sample facts.
- `rag/load_documents.py`: load UTF-8 text/Markdown documents with source filenames.
- `rag/create_vectorstore.py`: split text into overlapping chunks, create OpenAI embeddings through OpenRouter, and build persistent Chroma.
- `rag/retrieve.py`: query that same Chroma collection and return B's `{status, passages}` contract.
- `rag/rewrite_query.py`: rewrite a follow-up with limited history using the existing OpenRouter chat configuration; fallback to the original question on failure.
- `agents/inquiry_agent.py`: query B's MCP wrapper, then create a CrewAI inquiry agent that answers from the returned evidence.

## Setup (Windows PowerShell)

For a fresh setup only, run these commands from this folder in a Python 3.12 environment. If the existing project already has a .venv, .env, and vectorstore, skip setup.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Configure the chat provider with LLM_PROVIDER (openrouter or openai; see .env.example). The inquiry answer and query-rewrite follow that setting. The knowledge base uses OpenRouter for embeddings, so OPENROUTER_API_KEY is also required if chat uses OpenAI. No key or index belongs in Git.

```powershell
python -m rag.create_vectorstore
python app.py
```

After changing source documents, rebuild deliberately with `python -m rag.create_vectorstore --replace`. Rebuilding deletes and replaces the existing hotel collection; it does not run for every request. The embedding model and provider must match during both building and retrieval. If migrating from the former direct OpenAI configuration or changing the model, rebuild the index with `--replace`. Set `HOTEL_EMBEDDING_MODEL` before building if changed.

The cosine distance threshold `HOTEL_MAX_DISTANCE` defaults to `0.75`. It is a heuristic, not a guarantee that retrieved evidence answers the question; tune it using the team's fixed tests. The agent is instructed to decline when the retrieved passages do not contain the answer. LLM output is probabilistic and must be evaluated.

## B integration

- `retrieve_hotel_context(query, top_k=3)` returns `{"status":"ok", "passages":[{"text":"...", "source":"..."}]}` or `{"status":"empty", "passages":[]}`; errors propagate to B's MCP handler as `RETRIEVAL_ERROR`.
- `run_inquiry_agent(question, history, tool)` accepts the existing `get_hotel_info` CrewAI wrapper. Rewriting occurs before the MCP call because B's tool accepts only `query` and does not accept history.
- No additional MCP tool or agent is registered. B's `tools.py` adapts passages to context and sources.

## Suggested inquiry checks

1. Pool hours: 07:00–21:00 with `facilities.txt`.
2. Breakfast time and location: 06:30–10:30, Bambu Restaurant, `breakfast.txt`.
3. Gym: 24 hours, `facilities.txt`.
4. Shuttle frequency: every 30 minutes, `transport.txt`.
5. Check-in time: 15:00, `policies.txt`.
6. Ask for the pool, then ask `When does it close?`: rewrite the follow-up and answer 21:00.
7. Ask for an unprovided pet policy or breakfast price: acknowledge missing information.

See the verified results below for the checks actually run.


## Windows verification in the Member A prototype (2026-12-09)

- Before the fix, direct retrieval took 3.42 s, but the actual MCP call timed out at 30.01 s. The stack showed that opening Chroma first imported NumPy in the MCP worker thread before the embedding request was reached.
- The server now imports Chroma on its main thread before starting stdio, then runs retrieval in the worker thread. A real query through the normal MCP client returned pool hours and facilities.txt in 2.50 s on an initialized session. Tool discovery, menu lookup, an empty hotel inquiry, and refusal of a non-allowlisted tool were also verified.
- Real OpenRouter/CrewAI queries verified pool hours and source, the close-time follow-up using conversation history, breakfast time and location, and an honest statement that pet and cancellation policies were not documented. Gradio's chat callback was exercised directly; the browser UI was not exercised.
- The fictional transport guide confirms shuttle departures from the hotel lobby only. The inquiry path does not treat that fact as airport/ferry-terminal pickup or proof of the reverse trip. In the group repository, weather remains live through Member C's Open-Meteo service.
- The 0.75 cosine-distance cutoff was retained. In five sample queries, the expected source ranked first for pool (0.454), breakfast (0.319), transport (0.485), and policies (0.539); the nearest result for a laptop question (0.988) was excluded. Some unrelated passages for hotel questions still passed the cutoff, so this threshold is not an answer-quality guarantee.
- No order was placed. The existing .env and Chroma collection were not replaced.

Run the offline checks (no API requests, no orders):

    .\.venv\Scripts\python.exe -m unittest discover -s evaluation -v

The tests cover source/distance filtering, rewrite fallback, retrieval and generation errors, timeout cleanup/reconnect and disconnect, weather routing, and the unsupported airport pickup case.
