"""
Agno Framework Local Tutorial (Ollama): From Beginner to Advanced
-----------------------------------------------------------------
This script demonstrates running Agno entirely locally using Ollama:
1. Beginner: Simple local Ollama Agent with tools.
2. Intermediate: Stateful Local Agent with SQLite database storage.
3. Advanced: Local Multi-Agent Teams cooperating.
4. Production: AgentOS FastAPI wrapper serving your local models via API.
"""

from agno.agent import Agent
from agno.models.ollama import Ollama
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.yfinance import YFinanceTools
from agno.db.sqlite import SqliteDb
from agno.os import AgentOS
# Updated import to correct module path for AgentTeam
from agno.team import Team

print("🦙 Initializing Agno with Local Ollama Models...\n")

# Define the local model to use across all agents (ensure you ran 'ollama pull llama3.2')
local_model = Ollama(id="gpt-oss:120b-cloud")

# ==========================================
# PART 1: BEGINNER - Simple Local Tool Agent
# ==========================================
print("--- [Part 1] Running Beginner Local Agent ---")

beginner_agent = Agent(
    model=local_model,
    tools=[DuckDuckGoTools()],
    description="You are a helpful local AI research assistant.",
    markdown=True
)

beginner_agent.print_response("What are the core benefits of running local AI models?", stream=True)


# ==========================================
# PART 2: INTERMEDIATE - Stateful Local Agent
# ==========================================
print("\n--- [Part 2] Setting up Stateful Local Agent with DB ---")

# Setup persistent SQLite storage for session memory
db_storage = SqliteDb(db_file="agno_ollama_tutorial.db")

stateful_agent = Agent(
    name="Local Financial Analyst",
    model=local_model,
    tools=[YFinanceTools(enable_stock_price=True)],
    db=db_storage,
    add_history_to_context=True,
    description="You analyze financial market tickers locally. Present data concisely.",
    markdown=True
)

stateful_agent.print_response("Give me a quick update on AAPL stock price.", stream=True)


# ==========================================
# PART 3: ADVANCED - Local Multi-Agent Team
# ==========================================
print("\n--- [Part 3] Configuring Advanced Local Agent Team ---")

web_researcher = Agent(
    name="Web Scout",
    role="Gathers background context from the web",
    tools=[DuckDuckGoTools()],
    model=local_model
)

finance_specialist = Agent(
    name="Market Specialist",
    role="Analyzes finance and stock data",
    tools=[YFinanceTools(enable_stock_price=True)],
    model=local_model
)

local_team = Team(
    name="Local Enterprise Team",
    members=[web_researcher, finance_specialist],
    model=local_model,
    instructions=[
        "Work together to answer complex user queries.",
        "Combine search context with financial metrics.",
        "Keep responses well-structured and clear."
    ],
    markdown=True
)

local_team.print_response("Research recent news about Tesla (TSLA) and check its current stock price.", stream=True)


# ==========================================
# PART 4: PRODUCTION - AgentOS FastAPI Server
# ==========================================
# Exposes your local Ollama agents via clean production FastAPI endpoints.
# Run via terminal: uvicorn main:app --reload --port 8000

if __name__ == "__main__":
    print("\n--- [Part 4] Preparing AgentOS Local Server ---")
    
    agent_os = AgentOS(
        agents=[beginner_agent, stateful_agent],
        teams=[local_team]
    )
    
    app = agent_os.get_app()
    
    print("\n✅ Agno AgentOS configured with Ollama successfully!")
    print("To launch your local production API server, run:")
    print("  uvicorn agno_practice:app --reload --port 8000")
    print("Then open http://127.0.0.1:8000/docs to test your local LLM API endpoints.")