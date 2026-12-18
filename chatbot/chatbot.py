from langchain_openai  import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model_name="gpt-5.4")

chat_history = [
    SystemMessage(content="You are a helpful assistant.")
]

while True:
    user_input = input("You: ")

    chat_history.append(HumanMessage(content=user_input))

    if user_input.lower() == "exit" or user_input.lower() == "quit":
        break

    result = model.invoke(chat_history)
    
    print(f"Assistant: {result.content}")

    chat_history.append(AIMessage(content=result.content))

print(chat_history)

