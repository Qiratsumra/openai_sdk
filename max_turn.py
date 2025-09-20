import os
from dotenv import load_dotenv
from agents import Agent, Runner, enable_verbose_stdout_logging, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig, function_tool

load_dotenv()

enable_verbose_stdout_logging()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API KEY IS NOT FOUND!")

external_client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model= "gemini-2.0-flash",
    openai_client= external_client
)

config= RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)


# ----------------------------
# Simulated Tool: Order Tracking
# ----------------------------
@function_tool(name_override='order')
def track_order(order_id: str) -> str:
    if order_id == "123456":
        return "Your order #123456 is out for delivery and should arrive by tomorrow."
    else:
        return f"No tracking information found for Order ID: {order_id}."

# ----------------------------
# Simulated Tool: Return Item
# ----------------------------
@function_tool
def return_item(item_id: str) -> str:
    return f"Return initiated for item {item_id}. You will receive a return label via email."

# ----------------------------
# Simulated Tool: Product Recommendation
# ----------------------------
@function_tool
def recommend_product(category = "smartwatches", budget = 150) -> str:
    return (
        f"Here are 3 popular {category} under ${budget}:\n"
        "1. SmartFit Lite - $99\n"
        "2. ActiveTime Pro - $139 (IP68 waterproof)\n"
        "3. WristTrack Neo - $129"
    )

# ----------------------------
# Agent Definition
# ----------------------------
agent = Agent(
    name="Ecommerce",
    instructions=(
        "You are an intelligent customer support assistant for an e-commerce store. "
        "You can help with order tracking, returns, and product recommendations. "
        "Be friendly, concise, and ask clarifying questions when needed."
    ),
    tools=[track_order, return_item, recommend_product],
)

# ----------------------------
# Main Execution
# ----------------------------
if __name__ == "__main__":
   result = Runner.run_sync(agent, "Hi, I want to track my order and get smartwatch suggestions.My Buget is 25$. I want smartwatch for my mom", run_config= config, max_turns=25)
   print(result.final_output)













# @function_tool
# def get_weather(city):
#     return f"Weather in {city} is cloudy"

# frontend_agent = Agent(
#     name="Frontend Assistant",
#     instructions="You are a helpful frontend assistant only.",
#     tools=[get_weather]
# )

# result = Runner.run_sync(
#     frontend_agent, input="Weather in Karachi.", run_config=config,max_turns=25
# )

# print("\n")

# print(result.final_output)
# print("\n")
# print("\n")