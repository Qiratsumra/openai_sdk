import os
from dotenv import load_dotenv
from agents import Agent, Runner,set_tracing_disabled, AsyncOpenAI, OpenAIChatCompletionsModel, RunContextWrapper, enable_verbose_stdout_logging

enable_verbose_stdout_logging()
load_dotenv()
api_key=os.getenv("GEMINI_API_KEY")

set_tracing_disabled(disabled=True)

provider = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

MODEL=OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider,
)

def dynamic_instruction(ctx:RunContextWrapper,agent:Agent):
    return f"{agent.name} you are a helpful assistant for motivation only do not give any response other give only response for motivation related user question."


motivational_agent = Agent(
    name="Motivational Assistant",
    instructions=dynamic_instruction,
    model=MODEL
)

result= Runner.run_sync(
    starting_agent=motivational_agent,
    input=""" 
    1. I'm feel very sad today.
    2. Expalin digestion.
    """
)

# print(result.last_agent)
result.last_agent