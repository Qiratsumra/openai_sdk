import os
from dotenv import load_dotenv
from agents import Agent, Runner, RunConfig, OpenAIChatCompletionsModel, AsyncOpenAI, function_tool


load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API KET IS NOT FOUND!")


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

base_agent = Agent(
    name="BaseAssistant",
    instructions="You are a helpful assistant.",
)

# Simple clone
friendly_agent = base_agent.clone(
    name="FriendlyAssistant",
    instructions="You are a very friendly and warm assistant."
)

# Test both agents
query = "Hello, how are you?"

result_base = Runner.run_sync(base_agent, query,run_config=config)
result_friendly = Runner.run_sync(friendly_agent, query, run_config=config)

print("Base Agent:", result_base.final_output)
print("Friendly Agent:", result_friendly.final_output)




creative_agent = base_agent.clone(
    name="CreativeAssistant",
    instructions="You are a creative writing assistant.",
    
)

precise_agent = base_agent.clone(
    name="PreciseAssistant", 
    instructions="You are a precise, factual assistant.",
)

# Test creativity levels
query = "Describe a sunset."

result_creative = Runner.run_sync(creative_agent, query, run_config=config)
result_precise = Runner.run_sync(precise_agent, query, run_config=config)

print("Creative:", result_creative.final_output)
print("Precise:", result_precise.final_output)




@function_tool
def calculate_area(length: float, width: float) -> str:
    return f"Area = {length * width} square units"

@function_tool
def get_weather(city: str) -> str:
    return f"Weather in {city}: Sunny, 72°F"

# Base agent with one tool
base_agent = Agent(
    name="BaseAssistant",
    tools=[calculate_area],
    instructions="You are a helpful assistant."
)

# Clone with additional tool
weather_agent = base_agent.clone(
    name="WeatherAssistant",
    instructions="You are a weather and math assistant."
)

# Clone with different tools
math_agent = base_agent.clone(
    name="MathAssistant",
    # tools=[calculate_area],  # Same tools
    instructions="You are a math specialist."
)

print()
print()
print()
print(math_agent.tools)
result= Runner.run_sync(math_agent,input="""
                        1. calculate the area of rectangle, in which lenght is 20 and width is 2.034
                        2. What is weather in karachi today?
                        """, run_config=config)
print()
print()
print(result.final_output)


print()
print()
print()
print(weather_agent.tools)




# Demonstrate shared references
original_agent = Agent(
    name="Original",
    tools=[calculate_area],
    instructions="You are helpful."
)

# Clone without new tools list
shared_clone = original_agent.clone(
    name="SharedClone",
    instructions="You are creative.",

)

# Add tool to original
@function_tool
def new_tool() -> str:
    return "I'm a new tool!"

shared_clone.tools.append(new_tool)


# Check if clone also has the new tool
print("Original tools:", len(original_agent.tools))
print("Clone tools:", len(shared_clone.tools))      

