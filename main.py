import os
from dotenv import load_dotenv
from agents import Agent, Runner, OpenAIChatCompletionsModel, AsyncOpenAI, RunConfig, function_tool

load_dotenv()
# set_tracing_disabled(disabled=True)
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

@function_tool
def breaking_news():
    return "Breaking news: Pakistan wins the cricket world cup!"

plant_agent = Agent(
    name="Plant Agent",
    instructions="You are a plant expert agent. You can answer questions about plants, their care, and related topics like photosynthesis in detail.",
)


agent  = Agent(
    name="Assistant Agent",
    instructions="You are a helpful assistant.you can also hand off to other agents for specialized tasks like if user ask plant related question handsoff to 'plant_agent' .You can also use tools to get information.",
    handoffs=[plant_agent],
    tools=[breaking_news],
)
prompt =  """ 
        1. What is my current location?
        2. Any breaking news?
        3. What is photosynthesis?
    """
# Exercise for you All
result = Runner.run_sync(
    agent,
    input=prompt,
    run_config=config
)
print('='*50)
print("Result: ",result.last_agent.name)
print('='*50)
print(result.new_items)
print('='*50)
print("Result: ",result.context_wrapper.usage)