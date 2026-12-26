from dotenv import load_dotenv 
# from langchain.chat_models import init_chat_model
# from langchain.tools import tool
# from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable
import ollama
import re
import inspect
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




@traceable(name="Ollama Chat", run_type='llm')
def ollama_chat_traced(model,messages, options):
    """Wrapper around ollama.chat to add tracing."""
    return ollama.chat(model=model, messages=messages, options=options)



# ----- Agent Loop -----

@traceable(name="Langchain Agent Loop")
def run_agent_loop(question: str):
    tools = [get_product_price, apply_discount]
    # tool_dict = {t["function"]["name"]: t for t in tools} #this doesnt work because t.name comes from @tool within langchain. Since we're using Ollama, we need to manually set the names in the tool_dict

tool_dict = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount
}

def get_tool_description(tool_dict):
    descriptions = []
    for tool_name, tool_function in tool_dict.items():
        # __wrappped__ bypasses wrappers (e.g., @traceable adds *, config=None)
        original_function=getattr(tool_function, "__wrapped__",tool_function)
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(tool_function) or ""
        descriptions.append(f"{tool_name}{signature} - {docstring}")
    return "\n".join(descriptions)

tool_descriptions = get_tool_description(tool_dict=tool_dict)
tool_names = ", ".join( tool_dict.keys() )

react_prompt = f"""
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

                       Answer the following questions as best you can. You have access to the following tools:

                        {tool_descriptions}

                        Use the following format:

                        Question: the input question you must answer
                        Thought: you should always think about what to do
                        Action: the action to take, should be one of [{tool_names}]
                        Action Input: the input to the action
                        Observation: the result of the action
                        ... (this Thought/Action/Action Input/Observation can repeat N times)
                        Thought: I now know the final answer
                        Final Answer: the final answer to the original input question

                        Begin!

                        Question: {input}
                        Thought:{agent_scratchpad}
                                            
                                            """

    


    print(f"Questions: {question}")
    print("=" * 80)

    messages: list[dict[str, str] | ollama.Message] = [
       {"role": "system", "content": ("You are a helpful shopping assistant. "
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
                       "ask them which tier to use — do NOT assume one.")},
        {"role": "user", "content": question}
    ]

    for iteration in range(1, MAX_ITERATION + 1):
        print(f"Iteration {iteration} of {MAX_ITERATION}")
        response = ollama_chat_traced(messages)
        ai_message = response.message
        tool_calls = ai_message.tool_calls

        # Ollama puts the model's thinking in its own field when think=True
        if ai_message.thinking:
            print(f" [Thinking] {ai_message.thinking}")

        #if not tool calls, then this is the final answer
        if not tool_calls:
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content
        # Process only the First tool call
        tool_call = tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments
       

        print(f" [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tool_dict.get(tool_name)
        if not tool_to_use:
            raise ValueError(f"Tool {tool_name} not found in tool_dict")

        observation = tool_to_use(**tool_args)
        print(f" [Tool Observation] {observation}")
        messages.append(ai_message)
        messages.append({"role": "tool", "tool_name": tool_name, "content": str(observation)})

    print("Reached maximum iterations without a final answer.")
    return None

def main():
    print("Hello from agent-loop!")
    result = run_agent_loop("What is the price of a laptop with a gold discount?")


if __name__ == "__main__":
    main()
