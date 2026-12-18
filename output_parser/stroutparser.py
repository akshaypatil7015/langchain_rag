from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = HuggingFaceEndpoint(
    endpoint_url = "google/gemma-4-31B-it",
    task = "text-generation",)

model = ChatHuggingFace(llm=llm)

# first prompt template -> detailed report
template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"])

# second prompt template -> summary
template2 = PromptTemplate(
    template="Write a 5 line summary on the following. /n {text}",
    input_variables=["text"])

prompt1 = template1.invoke({"topic": "Black hole"})

result1 = model.invoke(prompt1)

prompt2 = template2.invoke({"text": result1.content})

result2 = model.invoke(prompt2)

print(result2.content)