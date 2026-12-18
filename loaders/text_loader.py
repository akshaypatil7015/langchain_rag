from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatOpenAI(model_name="gpt-5.4")

parser = StrOutputParser()

prompt = PromptTemplate(
    template = "write a summary of the following text: \n {text}",
    input_variables=['text']
    )

loader = TextLoader("loaders\\text1.txt")

document = loader.load()

chain = prompt | model | parser
print('*'*20)
print(chain.invoke({"text": document[0].page_content}))
print('*'*20)

