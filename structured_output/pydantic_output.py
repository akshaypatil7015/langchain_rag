from pydantic import BaseModel, Field
from typing import Optional

class student(BaseModel):
    name: str = "John Doe"
    age: Optional[int] = None
    cgpg: Optional[float] = Field(default=None,gt=3, lt=10)

n1= {"name": "Akshay", "age": "30", "cgpg": 6.7}

s1=student(**n1)

print(dict(s1))