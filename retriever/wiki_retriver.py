from langchain_community.retrievers import WikipediaRetriever

retriver = WikipediaRetriever(top_k_results=2, lang='en')

query = 'Indian premier league'
docs = retriver.invoke(query)

for i, doc in enumerate(docs):
    print(f'---result {i+1}---')
    print(f'content: \n{doc.page_content}')