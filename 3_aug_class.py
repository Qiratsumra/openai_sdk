import os
from dotenv import load_dotenv
from agents import Agent, Runner, enable_verbose_stdout_logging, AsyncOpenAI,OpenAIChatCompletionsModel, function_tool, ModelSettings, RunConfig

enable_verbose_stdout_logging()
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

provider = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider
)

config = RunConfig(
    model=model,
    model_provider=provider,
    tracing_disabled=True
)

@function_tool
def get_weather(city):
    return f"Cloudy Weather in {city}"

agent1 = Agent(
    name="Agent 01",
    instructions="You are helpful assistant!",
    model= ModelSettings(
        tool_choice='required'
    ),
    # tool_use_behavior="stop_on_first_tool",
    tools=[get_weather],
    
)

result =Runner.run_sync(
    agent1,
    input="""What is good or bad. 
    Weather in Karachi
    """,
    max_turns=3,
    run_config=config
)
