from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("loaders\\cricket.pdf")

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ".", " ", ""],
    chunk_size=200,
    chunk_overlap=0,
    )


chunks = splitter.split_documents(docs)

print(len(chunks))

#print(chunks[int(input("Enter the index of the chunk you want to see: "))].page_content)
for chunk in chunks:
    print("*"*25)
    print(chunk.page_content)
