import os
import asyncio
from dotenv import load_dotenv
from agents import Runner, Agent, AsyncOpenAI,set_default_openai_client, OpenAIChatCompletionsModel, RunConfig, Usage

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")


client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
) 

set_default_openai_client(client)
model = OpenAIChatCompletionsModel(
    model= "gemini-2.0-flash",
    openai_client= client
)

config= RunConfig(
    model=model,
    model_provider= client,
    tracing_disabled=True
)


agent = Agent(
    name="Assistant",
    instructions="You are a helpful researcher!",
    model=model,
)

async def main():
    result = await Runner.run(agent, "Tell me about Islamabad")
    print("Usage:", result.context_wrapper.usage.input_tokens_details)
    print("Usage:", result.context_wrapper.usage.output_tokens_details)
if __name__ == "__main__":
    asyncio.run(main())