from dotenv import load_dotenv 
# from langchain.chat_models import init_chat_model
# from langchain.tools import tool
# from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable
import ollama
load_dotenv()  # Load environment variables from .env file

MAX_ITERATION = 10
MODEL = "qwen3:1.7b"

# --- Tools (Langchain @tool decorator) ---

@traceable(run_type='tool')
def get_product_price(product: str) -> float:
    """Look up the price of a product in a catalog"""
    print(f"    => Executing get_product_price(product=`{product}`)")
    prices = {"laptop": 999.99, "keyboard": 499.99, "headphones": 199.99}
    return prices.get(product, 0.0) 


@traceable(run_type='tool')
def apply_discount(price: float, discount_type: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available discount tiers: Bronze, Silver, Gold
    """
    print(f"    => Executing apply_discount(price={price}, discount_type={discount_type})")
    discount_percentages = {"Bronze": 5, "Silver": 12, "Gold": 23}
    discount = discount_percentages.get(discount_type, 0)
    return round(price * (1 - discount / 100), 2)


tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in a catalog",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The name of the product to look up"
                    }
                },
                "required": ["product"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available discount tiers: Bronze, Silver, Gold",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "The original price of the product"
                    },
                    "discount_type": {
                        "type": "string",
                        "description": "The discount tier to apply (Bronze, Silver, Gold)"
                    }
                },
                "required": ["price", "discount_type"]
            }
        }
    }
]


# ----- Agent Loop -----

@traceable(name="Langchain Agent Loop")
def run_agent_loop(question: str):
    tools = [get_product_price, apply_discount]
    tool_dict = {t.name: t for t in tools}

    # Ollama: reasoning=True (a bool) turns on qwen3's thinking.
    # OpenAI: reasoning must be a dict; "summary" is what makes GPT-5 send its
    # thinking back. GPT-5 also only allows the default temperature.
    # llm = init_chat_model(f"ollama:{MODEL}", temperature=0.0, reasoning=True)
    llm = init_chat_model(
        "openai:gpt-5.4-mini",
        reasoning={"effort": "medium", "summary": "auto"},
    )


    llm_with_tools = llm.bind_tools(tools)

    print(f"Questions: {question}")
    print("=" * 80)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            )
        ),
        HumanMessage(content=question)
    ]

    for iteration in range(1, MAX_ITERATION + 1):
        print(f"Iteration {iteration} of {MAX_ITERATION}")
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # content_blocks normalizes reasoning across providers (OpenAI, Ollama, ...)
        for block in ai_message.content_blocks:
            if block["type"] == "reasoning" and block.get("reasoning"):
                print(f" [Thinking] {block['reasoning']}")

        #if not tool calls, then this is the final answer
        if not tool_calls:
            print(f"Final Answer: {ai_message.text}")
            return ai_message.text
        # Process only the First tool call
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f" [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tool_dict.get(tool_name)
        if not tool_to_use:
            raise ValueError(f"Tool {tool_name} not found in tool_dict")

        observation = tool_to_use.invoke(tool_args)
        print(f" [Tool Observation] {observation}")
        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    print("Reached maximum iterations without a final answer.")
    return None

def main():
    print("Hello from agent-loop!")
    result = run_agent_loop("What is the price of a laptop with a gold discount?")


if __name__ == "__main__":
    main()
