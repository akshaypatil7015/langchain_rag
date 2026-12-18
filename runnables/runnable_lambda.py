from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()

parser = StrOutputParser()

model = ChatOpenAI(model_name="gpt-5.4")

pass_through = RunnablePassthrough()

prompt = PromptTemplate(
    template= "generate a joke about {topic}",
    input_variables=['topic']
)

joke_gen_chain = RunnableSequence(prompt, model, parser)

def word_counter(text):
    return len(text.split())


parallel_chain = RunnableParallel({
    'joke': pass_through,
    'word count' : RunnableLambda(word_counter)
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

result = final_chain.invoke({'topic': input('enter topic: ')})

print(result)

