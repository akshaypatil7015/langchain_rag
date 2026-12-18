from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large", dimensions = 300)

doc = ["Virat Kohli is a famous Indian cricketer known for his aggressive batting style and leadership.",
       "sachin Tendulkar is a legendary Indian cricketer, often referred to as the 'God of Cricket', with numerous records in international cricket.",
       "Rahul Dravid is a former Indian cricketer and captain, known for his defensive batting skills and sportsmanship.",
       "bhuvneshwar Kumar is an Indian cricketer who specializes in swing bowling and has represented India in various international matches.",
       "MS Dhoni is a former Indian cricketer and captain, celebrated for his calm demeanor and strategic acumen."
       ]

query = input("Enter your query: ")

doc_embedding = embeddings.embed_documents(doc)
query_embedding = embeddings.embed_query(query)

cosine_similarities = cosine_similarity([query_embedding], doc_embedding)[0]

index,score = sorted(list(enumerate(cosine_similarities)),key=lambda x: x[1])[-1]

print(f"Query: {query}")

print(f"Most similar document: {doc[index]}")

print(f"Score: {score}")