import os
from dotenv import load_dotenv
from agents import Agent, Runner, OpenAIChatCompletionsModel, AsyncOpenAI, AgentOutputSchemaBase, set_tracing_disabled

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
set_tracing_disabled(disabled=True)


provider = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

class CustomAgentOutputSchema(AgentOutputSchemaBase):

    def is_plain_text(self) -> bool:
        return False
    
    def is_strict_json_schema(self) -> bool:
        return True
    
    def json_schema(self) -> dict:
        return {"type": "string"}
    
    def name(self) -> str:
        return "CustomPlainTextSchema"
    
    def validate_json(self, json_obj: str) -> str:
        if not isinstance(json_obj, str):
            raise ValueError("Output must be a string")
        return json_obj

# ✅ Attach schema to model, not Agent
model = OpenAIChatCompletionsModel(
    openai_client=provider,
    model="gemini-2.0-flash",
)

output_type = CustomAgentOutputSchema()

agent = Agent(
    name="CustomAgent",
    instructions="You are a helpful assistant",
    model=model,
    output_type=output_type.name
)

result = Runner.run_sync(starting_agent=agent,
    input="Hello, how are you?",
    
)

print(result.context_wrapper.usage)
