from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai  import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model_name="gpt-5.4")

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is the capital of India?")
]

result = model.invoke(messages)
messages.append(AIMessage(content=result.content))
print(messages)