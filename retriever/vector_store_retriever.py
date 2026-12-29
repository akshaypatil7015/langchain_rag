from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

doc=[
    Document(page_content='langchain helps developers build LLM application easily'),
    Document(page_content='chroma is a vector database optmized for llm based serach'),
    Document(page_content='embeddings convert text into high-dimensional vector'),
    Document(page_content='openAi provides powerful embedding model')
]

embedding_model = OpenAIEmbeddings()

# create a chroma vector store in memory
vector_store=Chroma.from_documents(
    documents=doc,
    embedding=embedding_model,
    collection_name='my_collection'
    )

retriever = vector_store.as_retriever(search_kwargs={'k':2})

query='what is chroma used for'
result=retriever.invoke(query)

for i,d in enumerate(result):
    print(f'---Result {i+1}---')
    print(f'content: \n {d.page_content}')