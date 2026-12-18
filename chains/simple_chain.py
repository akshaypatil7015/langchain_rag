from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = PromptTemplate(
    template = "generte 5 facts about {topic}",
    input_variables = ['topic']
)

model = ChatOpenAI(model_name="gpt-5.4")

parser = StrOutputParser()

chain = prompt | model | parser

topic = input("Enter topic : ")

result = chain.invoke({'topic': topic})

print(result)