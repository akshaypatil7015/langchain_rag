from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader

#load()

pdf_loader = DirectoryLoader(path="loaders\\script", glob="*.pdf", loader_cls=PyPDFLoader)
text_loader = DirectoryLoader(path="loaders\\script", glob="*.txt", loader_cls=TextLoader,
                              loader_kwargs={"encoding": "utf-8"})

pdf_docs = pdf_loader.load()
text_docs = text_loader.load()

docs = pdf_docs + text_docs

print(len(docs))

#lazy_load()

pdf_docs1 = pdf_loader.lazy_load()
text_docs1 = text_loader.lazy_load()

for doc in pdf_docs1:
    print(doc.metadata)

for doc in text_docs1:
    print(doc.metadata)