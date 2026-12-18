from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch

load_dotenv()

parser = StrOutputParser()

model = ChatOpenAI(model_name="gpt-5.4")

pass_through = RunnablePassthrough()

prompt1 = PromptTemplate(
    template= "generate a detailed report on {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template= "generate a summary of the text, \n {text}",
    input_variables=['text']
)

report_gen_chain = RunnableSequence(prompt1, model, parser)

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 500, RunnableSequence(prompt2, model, parser)),
    pass_through
    )

chain = RunnableSequence(report_gen_chain, branch_chain)

result = chain.invoke({'topic': input('enter topic: ')})

print(result)
