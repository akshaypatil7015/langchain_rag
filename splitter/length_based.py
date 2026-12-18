from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("loaders\\cricket.pdf")

docs = loader.load()

splitter = CharacterTextSplitter(
    separator="",
    chunk_size=500,
    chunk_overlap=0,
    )


chunks = splitter.split_documents(docs)
print("*"*25)
print(chunks[0].page_content)
print("*"*25)

