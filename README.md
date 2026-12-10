# ✈️ TripMate AI — Multi-Agent Travel Planner with Model Context Protocol (MCP)

A multi-agent travel planning system built with **LangGraph**, **FastAPI**, **Groq** (`openai/gpt-oss-20b`), **Model Context Protocol (MCP)**, and **PostgreSQL**. Building on the baseline multi-agent workflow from Part 1, Part 2 decouples external travel data tools behind standardized MCP servers—combining a remote Streamable HTTP MCP (**Tavily**), a local stdio MCP via `uvx` (**AviationStack**), and a custom local FastMCP stdio server (**OpenWeather**)—while isolating checkpoint persistence inside the `part2_mcp` PostgreSQL schema.

---

## 1. Problem Definition & Architectural Evolution

### Why Part 1 Needed MCP & Schema Isolation

- **Tightly Coupled Tool Logic**: Hardcoding external search or lookup helpers directly inside agent nodes makes tools harder to inspect, standardize, or swap across agents and workflows.
- **Inconsistent Transport & Server Lifecycles**: Remote web search APIs, third-party CLI/MCP packages, and local custom weather tools each behave differently unless wrapped through a uniform MCP client abstraction.
- **Shared-Database Collision Risk**: Reusing the same PostgreSQL instance across project stages without schema isolation risks mixing checkpoint tables or thread state across versions.
- **Brittle Local Paths & Environment Mismatches**: Hardcoded Windows drive paths can trigger `unicodeescape` errors or break across folders and containers if not resolved dynamically.

### Two-Stage Progression So Far

- **Part 1 — Sequential Multi-Agent Baseline**: Implemented the initial LangGraph travel planner and FastAPI interface with PostgreSQL persistence in the `public` schema.
- **Part 2 — Model Context Protocol (MCP) Integration (This Stage)**: Integrated `MultiServerMCPClient` (`langchain-mcp-adapters`) across remote HTTP (Tavily), `uvx` stdio (AviationStack), and custom FastMCP stdio (`custom_weather_mcp_server.py`), with `PostgresSaver` scoped to the `part2_mcp` schema.

---

## 2. Core Theoretical Concepts

### A. Stateful Agent Graphs & Reducers (`TravelState`)
- **Typed State Schema**: LangGraph coordinates specialist agents over a shared `TravelState` dictionary (`messages`, `user_query`, `flight_results`, `hotel_results`, `weather_results`, `itinerary`, `llm_calls`), where each node returns partial state updates.
- **Append Reducer on Messages (`Annotated[list[AnyMessage], operator.add]`)**: Conversation and status messages accumulate across agent steps via `operator.add`, while result fields (`flight_results`, `hotel_results`, `weather_results`, `itinerary`) store each stage's output cleanly.

### B. Model Context Protocol (MCP) & Transports
MCP standardizes how an application discovers and invokes tools from external or local servers:

- **Streamable HTTP (`tavily`)**: Connects over HTTP (`https://mcp.tavily.com/mcp/?tavilyApiKey=...`) and exposes `tavily_search` for live hotel and destination web search.
- **stdio via `uvx` (`aviationstack`)**: Spawns `aviationstack-mcp` as a child process over stdin/stdout with `AVIATION_STACK_API_KEY` passed in the environment for airport and airline reference lookups.
- **Custom FastMCP over stdio (`weather`)**: Launches `custom_weather_mcp_server.py` using `sys.executable` over stdin/stdout with `OPENWEATHER_API_KEY` in the environment, exposing `get_current_weather` and `get_forecast` tools. Because `MultiServerMCPClient` manages the stdio subprocess lifecycle, you do not need to start `custom_weather_mcp_server.py` manually in a separate terminal.

### C. Per-Server Initialization & Fault Isolation
- Loading all MCP servers inside a single initialization step can let one unreachable or misconfigured server block unrelated tool calls.
- Initializing `tavily`, `aviationstack`, and `weather` independently (`initialize_mcp`, `initialize_aviation_tools`, `initialize_weather_tools`) keeps failures isolated to the affected toolset rather than taking down the entire MCP layer.

### D. Dynamic Path Resolution & Token Trimming
- **Path Resolution**: Resolving local scripts relative to `Path(__file__).resolve().parent` (with raw-string fallback support for local Windows paths) avoids `\U` `unicodeescape` syntax errors and works reliably across directories.
- **Context Slicing**: Trimming large tool payloads (such as airport/airline listings or weather responses) before formatting prompts helps keep requests within Groq's `openai/gpt-oss-20b` tokens-per-minute budget.

### E. PostgreSQL Schema Isolation (`part2_mcp`)
Part 2 reuses the existing PostgreSQL database (`trip_947z`) while isolating its LangGraph checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) inside the `part2_mcp` schema via `options="-c search_path=part2_mcp,public"` on `psycopg.connect(...)`.

---

## 3. Tech Stack Breakdown

| Category | Technology / Package | Role in TripMate AI (Part 2) |
| :--- | :--- | :--- |
| **Agent Orchestration** | LangGraph (`StateGraph`, `START`, `END`) | Orchestrates the multi-agent travel workflow (`flight_agent` -> `hotel_agent` -> `weather_agent` -> `itinerary_agent` -> `final_agent`) with typed state. |
| **LLM Framework & Model** | LangChain Core, LangChain Groq (`ChatGroq` with `openai/gpt-oss-20b`) | Powers destination extraction, flight guidance synthesis, itinerary generation, and final travel formatting. |
| **MCP Layer** | MCP Python SDK (`FastMCP`), `langchain-mcp-adapters` (`MultiServerMCPClient`), `uv` / `uvx` | Connects to Tavily HTTP MCP, runs `aviationstack-mcp` via `uvx`, and serves custom weather tools from `custom_weather_mcp_server.py`. |
| **External Data APIs** | OpenWeather API, AviationStack API, Tavily API | Provides current weather and forecasts, airport/airline data, and web search results for hotel options. |
| **Backend & Serving** | FastAPI, Uvicorn, Jinja2, `python-dotenv`, `certifi` | Serves the web UI and `/api/travel` endpoint with SSL certificate bundle configuration. |
| **Persistence** | PostgreSQL, `psycopg`, `psycopg-pool`, `langgraph-checkpoint-postgres` | Stores LangGraph checkpoints under the `part2_mcp` schema. |
| **Frontend & Packaging** | HTML5, CSS3, JavaScript, Docker | Renders the travel planner UI (with Markdown & PDF export) and supports containerized deployment. |

---

## 4. Architecture & Data Flow

```text
User Query ──► FastAPI (/api/travel) ──► run_travel_agent()
                                              │
                                              ▼
                                        flight_agent
                                 (aviationstack-mcp via uvx stdio)
                                              │
                                              ▼
                                         hotel_agent
                               (tavily_search via streamable_http)
                                              │
                                              ▼
                                        weather_agent
                   (extract_destination + custom_weather_mcp_server.py stdio)
                                              │
                                              ▼
                                       itinerary_agent
                               (synthesizes day-by-day plan)
                                              │
                                              ▼
                                         final_agent
                  (formats final response & saves checkpoint in part2_mcp) ──► END
```

---

## 5. Project Structure & Setup

### Folder Structure

```text
TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp/
├── app.py                          # FastAPI application, UI route, and /api/travel endpoint
├── backend.py                      # TravelState, specialist agents, LangGraph workflow & part2_mcp PostgresSaver
├── mcp_client.py                   # MultiServerMCPClient config, per-server tool wrappers & extract_destination
├── custom_weather_mcp_server.py    # FastMCP server exposing get_current_weather and get_forecast
├── test.py                         # Diagnostic script to verify MCP server connections & tools
├── mcp_client_test.py              # Standalone Tavily MCP client test helper
├── tools/                          # Part 1 local custom tool modules (kept for reference)
│   ├── __init__.py
│   ├── flight_tool.py
│   └── tavily_tool.py
├── requirements.txt                # Pinned Python dependencies
├── Dockerfile                      # Container build definition
├── templates/
│   └── index.html                  # Travel planner frontend template
├── static/
│   ├── style.css                   # Frontend styles
│   └── script.js                   # Client logic for submitting trip queries and rendering results
├── LICENSE                         # MIT License
└── README.md
```

### Local Setup & Execution

#### 1. Clone the Repository

```bash
git clone https://github.com/Ujjawal07msd/TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp.git
cd TripMate-AI-A-Multi-Agent-Travel-Planner-with-LangGraph-Mcp
```

#### 2. Create Virtual Environment & Install Dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### 3. Configure Environment Variables (`.env`)

Create a `.env` file in the project root (not committed to Git):

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
DATABASE_URL=postgresql://user:password@host:5432/dbname?sslmode=require
```

#### 4. Create the `part2_mcp` Schema in PostgreSQL

Run in pgAdmin Query Tool or `psql` on your target database (`trip_947z`):

```sql
CREATE SCHEMA IF NOT EXISTS part2_mcp;
```

`backend.py` connects with `options="-c search_path=part2_mcp,public"` and calls `checkpointer.setup()` so checkpoint tables are created inside `part2_mcp`.

#### 5. Start the Server

```powershell
python app.py
```

Open http://127.0.0.1:8000 in your browser and submit a trip query to test flight, hotel, weather, and itinerary generation.

---

## 6. Testing & Deployment Notes

- **End-to-End MCP Verification**: Run a trip prompt such as `"Plan a 5 days Dubai trip from Delhi with flights, hotels, and sightseeing"` and check terminal logs to confirm `flight_agent`, `hotel_agent`, and `weather_agent` invoke their respective MCP tools. You can also run `python test.py` to list tools from all configured MCP servers.
- **Schema Check in pgAdmin**: Refresh `trip_947z` → **Schemas** → `part2_mcp` → **Tables** to verify checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) are populated under `part2_mcp` without affecting Part 1's `public` schema.
- **Path & Environment Safety**: Use raw strings or `Path(__file__).resolve().parent` + `sys.executable` for local MCP server paths so Windows backslashes (`\U`) do not cause `SyntaxError`s and child processes use the active Python environment.
- **Render Deployment**: Deploy with the same PostgreSQL database and `DATABASE_URL` in the same region, and ensure `Dockerfile` (if used) copies `mcp_client.py`, `custom_weather_mcp_server.py`, and dependencies from `requirements.txt`.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](./LICENSE) file for details.
