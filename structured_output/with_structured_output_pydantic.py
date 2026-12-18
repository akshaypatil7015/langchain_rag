from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import Optional, Literal
from pydantic import BaseModel, Field
    
load_dotenv()

model = ChatOpenAI(model_name="gpt-5.4")

# schema
class review(BaseModel):
    key_features: list[str] = Field(description="The key features of the product")
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="The sentiment of the review")
    pros: Optional[list[str]] = Field(default=None, description="A list of pros mentioned in the review")
    cons: Optional[list[str]] = Field(default=None, description="A list of cons mentioned in the review")
    name: Optional[str] = Field(default=None, description="The name of the reviewer unless mentioned in the review text")


structured_model = model.with_structured_output(review)

result = structured_model.invoke("""This smartphone offers excellent performance, a premium design, 
and a vibrant display that makes watching videos and playing games enjoyable. The camera captures sharp 
and detailed photos in daylight, although low-light performance could be improved. Battery life is impressive 
and lasts throughout most of the day with moderate usage. Apps open quickly, and multitasking feels smooth. 
However, the device gets slightly warm during extended gaming sessions. Overall, it provides a great balance 
of features, performance, and value for money. I would rate this smartphone 4.5 out of 5 stars.

Pros:
Premium design and excellent display quality.
Smooth performance and fast app loading.
Good daylight photography and video quality.
Reliable battery life for everyday use.

Cons:
Camera performance could be better in low light.
Device gets warm during extended gaming sessions.
Preinstalled apps consume storage space.
Charging speed could be faster.
""")

print(result)