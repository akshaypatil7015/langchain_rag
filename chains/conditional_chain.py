from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model = ChatOpenAI(model_name="gpt-5.4")

parser = StrOutputParser()

review1 = "The laptop is fantastic! It boots up quickly, handles multiple applications smoothly, and the battery easily lasts through my workday. The display is sharp, and the keyboard is very comfortable for long typing sessions. I'm extremely satisfied with its performance and value for money."
review2 = "I'm very disappointed with this smartphone. The battery drains rapidly, the phone heats up during video calls, and the camera produces blurry pictures in low light. Apps also freeze occasionally, making the overall experience frustrating. I expected much better quality for the price."
review3 = "The TV has a 43-inch screen with decent picture quality and standard sound output. It supports popular streaming applications, and the remote is easy to use. The installation process was straightforward. Overall, it meets my basic entertainment needs, but I haven't noticed anything particularly impressive or disappointing."

review = [review1,review2,review3]


class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative', 'neutral'] = Field(description='give the sentiment of feedback/review')

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template = 'classify the sentiment of the following feedback text into positive or negative. \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction': parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model | parser2

prompt_positive = PromptTemplate(
    template = 'write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt_negative = PromptTemplate(
    template = 'write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive', prompt_positive | model | parser),
    (lambda x:x.sentiment == 'negative', prompt_negative | model | parser),
    RunnableLambda(lambda x: "Sentiment is neutral or could not find sentiment")
)

chain = classifier_chain | branch_chain

for i in review:
    print(chain.invoke({'feedback': i}))
    print()