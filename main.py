from typing import List

from liteLLM_auth import get_api_key
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_litellm import ChatLiteLLM
# from tavily import TavilyClient
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

load_dotenv()

# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over internet
#     Args:
#         query (str): query to search for
#     Returns:
#         The search result
#     """
#     print(f"Searching for {query}")
#     # return "Tokyo weather is sunny"
#     return tavily.search(query=query)

class Source(BaseModel):
    """Schema for a source used by the agent"""

    url:str = Field(description="The URL to the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer:str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="A list of sources used to generate the answer")

llm = ChatLiteLLM(
    api_key=get_api_key(),
    model="openai/us.anthropic.claude-sonnet-4-6",
    api_base="https://llm.ai.fico.com/"

)
# tools = [search]
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages":HumanMessage(content="Search for job posting for JAVA backend engineer having 6 years of expirence with some exposure of LLMs, langchain, langgraph")})
    print(result)


if __name__ == "__main__":
    main()
