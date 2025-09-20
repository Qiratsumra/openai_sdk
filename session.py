import os
from dotenv import load_dotenv
from agents import Agent, Runner,set_tracing_disabled, AsyncOpenAI, OpenAIChatCompletionsModel, RunContextWrapper, enable_verbose_stdout_logging, SQLiteSession
import asyncio
import pprint

# enable_verbose_stdout_logging()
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

assistant = Agent(
    name="Assistant",
    instructions="You are helpful assistant",
    model=MODEL
)

session= SQLiteSession("user_input","conversations.db")

# async def main():
#     # get the history
#     user_data = await session.get_items()
#     # pprint.pprint(user_data)

#     for user in user_data:
#         print(f"{user['role']} : {user['content']}")

#     # add new items
#     new_items = [
#     {"role": "user", "content": "hello"},
#     {"role": "assistant", "content": "kese ho"}
# ]
#     await session.add_items(new_items)
    
#     # remove last item
#     remove_last_message = await session.pop_item()
#     print(remove_last_message)

# asyncio.run(main())

while True:
    prompt= input("Enter your question: ")

    if prompt =="exist": 
        break
    result = Runner.run_sync( starting_agent=assistant, input=prompt, session=session)
    print(result.final_output)
