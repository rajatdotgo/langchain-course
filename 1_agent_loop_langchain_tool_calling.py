import os
from pyexpat.errors import messages

from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable
from liteLLM_auth import get_api_key

MAX_ITERATIONS = 10
MODEL = "us.anthropic.claude-sonnet-4-6"

# --- tools (LangChain @toll decorator)

@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog"""
    print(f"      >> Looking up price for {product}")
    prices = {"laptop": 1299.99, "headphones": 149.96, "keyboard": 123}
    return prices.get(product, 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price
    Available tiers: bronze, silver, gold."""
    print(f"      >> Applying discount tier {discount_tier} on price: {price}")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)

# --- Agent Loop ---

@traceable(name="LangChain Agent Loop")
def run_agent(questions: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(
        MODEL,
        temperature=0,
        model_provider="openai",
        api_key=get_api_key(),
        base_url="https://llm.ai.fico.com/"
    )

    llm_with_tools = llm.bind_tools(tools)
    print(f"Questions: {questions}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                """You are a helpful shopping assistant. 
                You have access to a product catalog. 
                and a discount tool.
                STRICT RULES - you must follow these exactly:
                1. NEVER guess or assume any product price.
                You MUST call get_product_price first to get the real price.
                2. Only call apply_discount AFTER you have received a price from 
                get_product_price. Pass the exact price returned by get_product_price - 
                do NOT pass a made-up number.
                3. NEVER calculate discounts yourself using math.
                Always use apply_discount tool.
                4. If the user does not specify a discount tier, ask them which tier to use -
                do NOT assume one.
                """
            )
        ),
        HumanMessage(content=questions)
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"Iteration: {iteration}")

        ai_messages = llm_with_tools.invoke(messages)
        tool_calls = ai_messages.tool_calls
        if not tool_calls or iteration == MAX_ITERATIONS:
            print(f"Final answer: {ai_messages.content}")
            return ai_messages.content

#       Process only the FIRST tool call - force one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args")
        tool_call_id = tool_call.get("id")

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        # This would a python langchain tool which we can invoke
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found.")

        observation = tool_to_use.invoke(tool_args)

        print(f" [Tool Result] {tool_name}: {observation}]")

        messages.append(ai_messages)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )
    print("ERROR: Max iterations reached without a final answer.")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")
    print(result)