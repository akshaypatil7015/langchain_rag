from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

loader = PyPDFLoader("loaders\\cricket.pdf")

docs = loader.load()

print(docs[0])



"""
load_dotenv()

model = ChatOpenAI(model_name="gpt-5.4")

prompt = PromptTemplate(
    template = "write a summary of the following text: \n {text}",
    input_variables=['text']
    )

parser = StrOutputParser()

chain = prompt | model | parser
"""