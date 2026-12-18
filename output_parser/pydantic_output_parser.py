from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

llm = HuggingFaceEndpoint(
    endpoint_url = "google/gemma-4-31B-it",
    task = "text-generation",)

model = ChatHuggingFace(llm=llm)

class person(BaseModel):
    name: str = Field(description = "name of the person")
    age: int = Field(gt=18, description = "Age of the person")
    city: str = Field(description = "name of the City of the person belongs to")

perser = PydanticOutputParser(pydantic_object = person)

template = PromptTemplate(
    template = "generate the name, age and city of a fictional {place} person. \n {format_instruction}",
    input_variables = ["place"],
    partial_variables = {'format_instruction': parser.get_format_instructions()}
)

prompt = template.invoke({'place': "indian"})

result = model.invoke(prompt)

final_result = parser.parse(result.content)

print(final_result)

# by using chain

chain = template | model | parser

final_result = chain.invoke({'place': 'england'})

print(final_result)