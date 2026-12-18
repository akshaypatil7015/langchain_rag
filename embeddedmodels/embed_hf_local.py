from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

text = "delhi is the capital of india"

text1 = """
Open-source LLMs: They may require significant computing resources, technical expertise for setup and maintenance, and additional work to ensure security and performance.

Closed-source LLMs: They can involve recurring API costs, limited access to model internals, less control over customization, and dependency on an external provider.
"""

vector_query = embeddings.embed_query(text)
vector_doc = embeddings.embed_documents(text1)

print(vector_query)

print()
print(vector_doc)
