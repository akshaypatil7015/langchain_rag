from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_classic.retrievers import MultiQueryRetriever

load_dotenv()

embedding_model = OpenAIEmbeddings()

all_docs=[
    Document(page_content='regular walking boosts heart health and can reduce symptons of depression',
             metadata={'source':'H1'}),
    Document(page_content='consuming leafy greens and fruits helps detox the body and improve longevity',
             metadata={'source':'H2'}),
    Document(page_content='deep sleep is crucial for cellular repair imotation regulation',
             metadata={'source':'H3'}),
    Document(page_content='mindfullness and controlled breathing lower cortisol and improve mental clarity',
             metadata={'source':'H4'}),
    Document(page_content='drinking sufficient water throught the day helps maintain metabolism and energy',
             metadata={'source':'H5'}),
    Document(page_content='the solar energy system is modern homes helps balance electricity demand',
             metadata={'source':'I1'}),
    Document(page_content='python balances readability with power, making it popular system designed language',
             metadata={'source':'I2'}),
    Document(page_content='photosynthesis enables plants to produce energy by converting sunlight',
            metadata={'source':'I3'}),
    Document(page_content='the 2022 fifa worldcup was held in quatar and drew golbal energy and excitment',
             metadata={'source':'I4'}),
    Document(page_content='black holes behind spacetime and store immense gravitational energy',
             metadata={'source':'I5'})
    ]

vectorstore= FAISS.from_documents(
    documents=all_docs,
    embedding=embedding_model,
    )

similarity_retriever = vectorstore.as_retriever(
    search_type='similarity',
    search_kwargs={'k':5}
    )

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever = vectorstore.as_retriever(search_kwargs={'k':5}),
    llm = ChatOpenAI(model_name="gpt-5.4")
)

query = 'how to improve energy levels and maintain balance'
similarity_res = similarity_retriever.invoke(query)
multi_query_res = multi_query_retriever.invoke(query)


for i,d in enumerate(similarity_res):
    print(f'---Result {i+1}---')
    print(f'content: \n {d.page_content}')

print('*'*100)

for i,d in enumerate(multi_query_res):
    print(f'---Result {i+1}---')
    print(f'content: \n {d.page_content}')