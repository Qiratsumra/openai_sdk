import os
from dotenv import load_dotenv
from agents import Agent, Runner, OpenAIChatCompletionsModel, AsyncOpenAI, set_tracing_disabled, WebSearchTool

load_dotenv()
set_tracing_disabled(disabled=True)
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

customer_agent = Agent(
    name="Customer Agent",
    instructions="You are a customer support agent. You can assist with customer inquiries and issues.",
    tools=[WebSearchTool()],
    model=model
)

result =  Runner.run_sync(
    customer_agent,
    input="What is the current price of btc coin?"
)
print(result.final_output)