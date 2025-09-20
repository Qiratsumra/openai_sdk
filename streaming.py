import os
import asyncio
from dotenv import load_dotenv
from agents import Agent, Runner, RunConfig, AsyncOpenAI,OpenAIChatCompletionsModel
from openai.types.responses import ResponseTextDeltaEvent

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")


client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

MODEL = OpenAIChatCompletionsModel(
    model= "gemini-2.0-flash",
    openai_client= client
)

config = RunConfig(
    model= MODEL,
    model_provider= client,
    tracing_disabled=True
)

agent = Agent(
        name="Joker Agent",
        instructions="You are a helpful assistant.",
    )

async def main():

    result = Runner.run_streamed(agent, input="Please tell me 5 jokes.", run_config=config)
    async for events in result.stream_events(): #return async events like a list
        print(events)

    print(result.final_output)



if __name__ == "__main__":
    asyncio.run(main())