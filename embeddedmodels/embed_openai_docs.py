from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large", dimensions = 20)

doc = ["delhi is the capital of India", 
       "India is a country in South Asia", 
       "The population of India is over 1.3 billion",
       "India has a rich cultural heritage",
       ]

embedding_vector = embeddings.embed_documents(doc)

print(str(embedding_vector))