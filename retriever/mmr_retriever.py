from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding_model = OpenAIEmbeddings()

docs = [
    Document(page_content='langchain makes it easy to work with llms'),
    Document(page_content='lang chain is used to build llm based applications'),
    Document(page_content='chroma is used to store and search document embeddings'),
    Document(page_content='embeddings are vector representation of text'),
    Document(page_content='MMR helps you get diverse results when doing similarity search'),
    Document(page_content='langchain supports chroma, FAISS, Pinecone and more')
    ]

vectorstore= FAISS.from_documents(
    documents=docs,
    embedding=embedding_model,
    )

retriever = vectorstore.as_retriever(
    search_type='mmr',
    search_kwargs={'k':3, 'lambda_mult':0.5}
    )

query = 'what is langchain'
results = retriever.invoke(query)

for i,d in enumerate(results):
    print(f'\n---Result {i+1}---')
    print(f'content: \n {d.page_content}')