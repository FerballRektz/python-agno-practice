"""
Agno Boilerplate — most commonly used Agent features in one file.
Run with: uv run main.py
Requires: OPENAI_API_KEY set in a .env file (or swap the model below).
"""

import asyncio  # noqa: I001

from agno.agent import Agent # type: ignore
from agno.models.ollama import Ollama # type: ignor
from agno.tools.duckduckgo import DuckDuckGoTools  # example tool, optional
from pydantic import BaseModel, Field # type: ignor
from agno.tools import Toolkit  # base class for self-built toolkits

# ---------------------------------------------------------------------------
# 1. BASIC AGENT
# ---------------------------------------------------------------------------
basic_agent = Agent(
    model=Ollama(id="gpt-oss:120b-cloud"),
    name="BasicAssistant",
    description="A helpful general-purpose assistant.",
    instructions=[
        "Be concise and clear.",
        "Use markdown formatting when helpful.",
    ],
    markdown=True,
    add_datetime_to_context=True,   # gives the agent a sense of time
)


# ---------------------------------------------------------------------------
# 2. AGENT WITH TOOLS
# ---------------------------------------------------------------------------

def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: The name of the city.
    """
    # pretend this calls a real weather API
    return f"It's sunny and 24°C in {city}."

tool_agent_1 = Agent(
    model=Ollama(id="gpt-oss:120b-cloud"),
    tools=[get_weather],
    markdown=True,
)
# Prebuilt 
tool_agent_2 = Agent(
    model=Ollama(id="gpt-oss:120b-cloud"),
    name="ResearchAssistant",
    tools=[DuckDuckGoTools()],
    instructions=["Search the web when you need current information."],
    markdown=True,
)

# Self-built toolkit
class MathTools(Toolkit):
    def __init__(self):
        super().__init__(name="math_tools")
        self.register(self.add)
        self.register(self.multiply)

    def add(self, a: float, b: float) -> str:
        """Add two numbers."""
        return str(a + b)

    def multiply(self, a: float, b: float) -> str:
        """Multiply two numbers."""
        return str(a * b)

tool_agent_3 = Agent(
    model=Ollama(id="gpt-oss:120b-cloud"),
    tools=[MathTools()],
    markdown=True,
)


# ---------------------------------------------------------------------------
# 3. AGENT WITH SESSION STATE + HISTORY (stateful, multi-turn)
# ---------------------------------------------------------------------------
stateful_agent = Agent(
    model=Ollama(id="gpt-oss:120b-cloud"),
    name="StatefulAssistant",
    add_history_to_context=True,     # remembers prior turns in the session
    num_history_runs=5,
    session_state={"user_name": "Guest", "counter": 0},
    add_session_state_to_context=True,
)


# ---------------------------------------------------------------------------
# 4. AGENT WITH STRUCTURED OUTPUT (Pydantic schema)
# ---------------------------------------------------------------------------
class MovieRecommendation(BaseModel):
    title: str = Field(..., description="Movie title")
    year: int = Field(..., description="Release year")
    reason: str = Field(..., description="Why it's recommended")


structured_agent = Agent(
    model=Ollama(id="gpt-oss:120b-cloud"),
    name="MovieBot",
    output_schema=MovieRecommendation,
)


# ---------------------------------------------------------------------------
# 5. RUNNING AGENTS — sync
# ---------------------------------------------------------------------------
def run_examples():
    print("\n=== 1. print_response (simplest) ===")
    basic_agent.print_response("Give me a one-sentence fun fact about octopuses.")

    print("\n=== 2. run() and inspect output ===")
    response = basic_agent.run("What's 15% of 240?")
    print(response.content)

    print("\n=== 3. streaming ===")
    basic_agent.print_response("Write a haiku about the ocean.", stream=True)

    print("\n=== 4. tool-using agent ===")

    tool_agent_1.print_response("What's the weather in Manila?")
    tool_agent_2.print_response("Top story for today")
    tool_agent_3.print_response("What's 5 plus 7?")
    print("\n=== 5. stateful agent across turns ===")
    stateful_agent.run("Remember my name is Alex.", user_id="user_1", session_id="s1")
    resp = stateful_agent.run("What's my name?", user_id="user_1", session_id="s1")
    print(resp.content)

    print("\n=== 6. structured output ===")
    movie = structured_agent.run("Recommend a good sci-fi movie.")
    print(movie.content)  # This is a MovieRecommendation instance


# ---------------------------------------------------------------------------
# 6. RUNNING AGENTS — async (arun / aprint_response)
# ---------------------------------------------------------------------------
async def run_async_examples():
    print("\n=== async run ===")
    response = await basic_agent.arun("Name one benefit of async programming.")
    print(response.content)

    print("\n=== async print_response ===")
    await basic_agent.aprint_response("Tell me a short joke.")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_examples()
    asyncio.run(run_async_examples())