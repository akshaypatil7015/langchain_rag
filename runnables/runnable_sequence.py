from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence

load_dotenv()

parser = StrOutputParser()

model = ChatOpenAI(model_name="gpt-5.4")

prompt1 = PromptTemplate(
    template= "write a joke about {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template= "explain the following {text}",
    input_variables=['text']
)

chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)

result = chain.invoke({'topic': input("enter topic: ")})

print(result)