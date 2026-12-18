from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

load_dotenv()

parser = StrOutputParser()

model = ChatOpenAI(model_name="gpt-5.4")

pass_through = RunnablePassthrough()

prompt1 = PromptTemplate(
    template= "generate a joke about {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template= "explain the following joke: {text}",
    input_variables=['text']
)

joke_gen_chain = RunnableSequence(prompt1, model, parser)

parallel_chain = RunnableParallel({
    'joke': pass_through,
    'summary' : RunnableSequence(prompt2, model, parser)
})

final_chain = RunnableSequence(joke_gen_chain , parallel_chain)

result = final_chain.invoke({'topic': input('enter topic: ')})

print(f'Joke: {result['joke']}')
print()
print(f'summary: {result['summary']}')

