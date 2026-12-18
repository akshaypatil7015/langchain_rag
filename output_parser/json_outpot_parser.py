from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    endpoint_url = "google/gemma-4-31B-it",
    task = "text-generation",)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

template = PromptTemplate(
    template = "give me 5 facts about {topic} \n {format_instruction}",
    input_variables = ["topic"],
    partial_variables = {"format_instruction": parser.get_format_instructions()}
)

prompt = template.format()

result = model.invoke(prompt)

final_result = parser.parse(result.content)

print(final_result)


# by using chain

chain = template | model | parser

resul = chain.invoke({"topic": "Black hole"})

print(result)