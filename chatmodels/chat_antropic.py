from langchain_anthropic import ChatAnthropic

from dotenv import load_dotenv

load_dotenv()

model = ChatAnthropic(model_name="claude-3-opus")

result = model.invoke("Hello! How are you today?")

print(result.content)