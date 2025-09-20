import os
from dotenv import load_dotenv
from agents import Agent, Runner, OpenAIChatCompletionsModel, AsyncOpenAI,set_tracing_disabled,RunContextWrapper, FunctionTool

from pydantic import BaseModel

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY environment variable not set")

set_tracing_disabled(disabled=True)

provider = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

MODEL = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider
)


# def do_some_work(data: str) -> str:
#     return "done"


class FunctionArgs(BaseModel):
    username: str
    age: int


async def run_function(ctx: RunContextWrapper, args: str) -> str:
    parsed = FunctionArgs.model_validate_json(args)
    return f"{parsed.username} is {parsed.age} years old"


tool = FunctionTool(
    name="process_user",
    description="Processes extracted user data",
    on_invoke_tool=run_function,
    params_json_schema=FunctionArgs.model_json_schema()
  
)

agent = Agent(
    name="Agent",
    instructions="You are a helpful assistant that uses tools.",
    model=MODEL,
    tools=[tool],
)

async def main():
    result = await Runner.run(agent, "Extract the username and age from this text: 'Alice is 30 years old' and process it using the tool.")
    print("Result:", result.final_output)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())