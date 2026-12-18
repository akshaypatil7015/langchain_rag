
from langchain_openai importOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = OpenAI(model_name="gpt-3.5-turbo-instruct")

result = llm.invoke("Write a one-line definition of machine learning")

print(result)
