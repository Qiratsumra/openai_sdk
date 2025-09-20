import os
import asyncio
from agents import Runner, Agent, OpenAIChatCompletionsModel, AsyncOpenAI, set_tracing_disabled, RunContextWrapper, function_tool
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
set_tracing_disabled(disabled=True)

if not api_key:
    raise ValueError("API KEY IS NOT FOUND!")

external_client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client= external_client
)

class UserInfo(BaseModel):
    name: str
    age: int
    skills: str
    education: str
    experience: str

@function_tool
def career_advisor(wrapper:RunContextWrapper[UserInfo]):
    ctx = wrapper.context
    if ctx.skills and ctx.education and ctx.experience:
        return f"""
        give career advice
        """
    else:
        return "Please provide complete information to build a resume."


resume_builder_agent = Agent(
    name="Resume Builder Agent",
    instructions="""
you are career advisor agent, you give career advice based on user information. Also givr company name and job title to build a resume.""",
    model=model,
    tools=[career_advisor]
)

async def main():
    user_details = UserInfo(
        name="Alice",
        age=28,
        skills="Python, Data Analysis",
        education="Bachelor's in Computer Science",
        experience="3 years in software development"
    )

    result =await Runner.run(
        starting_agent=resume_builder_agent,
        input="my name is Alice, I am 28 years old, I have skills in Python and Data Analysis, I have a Bachelor's degree in Computer Science, and I have 3 years of experience in software development.give career advice",
        context=user_details
    )

    
    print(result.final_output)

def start():
    asyncio.run(main())

start()

