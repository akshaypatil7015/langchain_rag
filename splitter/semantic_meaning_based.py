from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

text = """
It enables computers to learn patterns from data.
Supervised learning uses labeled data for training.

Regression and classification are examples of supervised learning.
Python is a popular programming language for data science.

It provides libraries such as pandas and NumPy.
Pandas is used for data manipulation and analysis.
NumPy provides support for numerical operations.

SQL is used to retrieve and manipulate data from databases.
It supports operations such as filtering, grouping, and joining.

Data scientists use SQL to extract data for analysis.
Machine learning is a branch of artificial intelligence.
"""
text_splitter = SemanticChunker(
    OpenAIEmbeddings(),
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=0.5
    )

docs = text_splitter.split_text(text)

print(len(docs))
print("*"*25)
print(docs[0])
print("*"*25)
print(docs[1])
print("*"*25)
print(docs[2])
