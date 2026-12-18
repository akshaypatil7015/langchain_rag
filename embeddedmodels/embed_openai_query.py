from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large", dimensions = 15)

embedding_vector = embeddings.embed_query("India")

print(str(embedding_vector))