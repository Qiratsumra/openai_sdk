import os
from dotenv import load_dotenv
from agents import Agent, Runner, OpenAIChatCompletionsModel, AsyncOpenAI, set_tracing_disabled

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

python_agent = Agent(
    name="Python Agent",
    instructions="Your are helpfull python assistant. You can write and execute python code.",
    model=model
)

nextjs_agent = Agent(
    name="Next.js Agent",
    instructions="You are a Next.js expert. You can write and execute Next.js code.",
    model=model
)

triage_agent = Agent(
    name="Triage Agent",
    instructions="You are a triage agent. You will decide which agent should handle the request based on the input.",
    handoffs=[python_agent, nextjs_agent],
    model=model
)

result = Runner.run_sync(
    triage_agent,
    input="Explain how to create a simple Next.js application that fetches data from an API and displays it on a page."
)
print(result.final_output)
print("\n")
print(result.last_agent)
