
import os
import json
import requests

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_classic.agents import create_react_agent, AgentExecutor

# Load environment variables
load_dotenv()

# -------------------------------
# 1. DuckDuckGo Search Tool
# -------------------------------

search_tool = DuckDuckGoSearchRun()


# -------------------------------
# 2. Weather Tool
# -------------------------------

@tool
def get_weather_data(city: str) -> str:
    """Get current weather information for a given city."""

    api_key = os.getenv("WEATHERSTACK_API_KEY")

    if not api_key:
        return "Weatherstack API key is missing."

    url = "https://api.weatherstack.com/current"

    params = {
        "access_key": api_key,
        "query": city
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()

        data = response.json()

        if "error" in data:
            return json.dumps(data["error"])

        return json.dumps(data, indent=2)

    except requests.RequestException as e:
        return f"Weather API request failed: {e}"


# -------------------------------
# 3. Initialize Groq LLM
# -------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# -------------------------------
# 4. Define ReAct Prompt Locally
# -------------------------------

template = """Answer the following questions as best you can.

You have access to the following tools:

{tools}

Use the following format:

Question: the input question
Thought: think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat)
Thought: I now know the final answer
Final Answer: the final answer

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

prompt = PromptTemplate.from_template(template)


# -------------------------------
# 5. Create ReAct Agent
# -------------------------------

tools = [
    search_tool,
    get_weather_data
]

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)


# -------------------------------
# 6. Create Agent Executor
# -------------------------------

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True
)


# -------------------------------
# 7. Invoke Agent
# -------------------------------

response = agent_executor.invoke({
    "input": "What is the current temperature of Gurgaon?"
})

print("\nFinal Response:")
print(response["output"])
