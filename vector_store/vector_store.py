from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

doc1 =Document(page_content="""Chennai Super Kings (CSK) is one of the most popular 
        teams in the Indian Premier League. The franchise is based in Chennai,
        Tamil Nadu. CSK has traditionally been led by MS Dhoni.
        The team is known for its consistency and strong performance
        in IPL tournaments. Its home ground is M. A. Chidambaram Stadium.
        """,
        metadata={
            "team": "Chennai Super Kings",
            "short_name": "CSK",
            "captain": "MS Dhoni",
            "category": "team",
            "city": "Chennai"
        }
    )

doc2 = Document(page_content="""Mumbai Indians (MI) is a successful franchise in the 
        Indian PremierLeague. The team represents Mumbai, Maharashtra. Mumbai Indians
        have been led by players such as Rohit Sharma and Hardik Pandya.
        The franchise is known for its strong batting and bowling lineup.
        Its home ground is Wankhede Stadium.
        """,
        metadata={
            "team": "Mumbai Indians",
            "short_name": "MI",
            "captain": "Hardik Pandya",
            "category": "team",
            "city": "Mumbai"
        }
    )

doc3 = Document(page_content="""Royal Challengers Bengaluru (RCB) represents 
        Bengaluru in the Indian Premier League. The team has featured popular players
        such as Virat Kohli, AB de Villiers and Chris Gayle.
        RCB won its maiden IPL championship in 2025.
        Its home ground is M. Chinnaswamy Stadium.
        """,
        metadata={
            "team": "Royal Challengers Bengaluru",
            "short_name": "RCB",
            "captain": "Rajat Patidar",
            "category": "team",
            "city": "Bengaluru"
        }
    )

doc4 =Document(page_content="""Kolkata Knight Riders (KKR) is an IPL franchise
        representing Kolkata, West Bengal. The team has won multiple IPL
        championships. Some famous players associated with KKR include Andre
        Russell, Sunil Narine and Gautam Gambhir. Its home ground is Eden Gardens.
        """,
        metadata={
            "team": "Kolkata Knight Riders",
            "short_name": "KKR",
            "captain": "Ajinkya Rahane",
            "category": "team",
            "city": "Kolkata"
        }
    )

doc5 = Document(page_content="""Rajasthan Royals (RR) represents Jaipur in the Indian
        Premier League. The franchise won the inaugural IPL season in 2008.
        Famous players associated with the team include Shane Warne,
        Sanju Samson and Jos Buttler. Its home ground is Sawai Mansingh Stadium.
        """,
        metadata={
            "team": "Rajasthan Royals",
            "short_name": "RR",
            "captain": "Riyan Parag",
            "category": "team",
            "city": "Jaipur"
        }
    )

docs = [doc1, doc2, doc3, doc4, doc5]

vector_store = Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory="chroma_db",
    collection_name="ipl_teams",
)

vector_store.add_documents(docs)

vector_store.get(include=[]) #---> to retrieve all documents in the vector store

res = vector_store.similarity_search("who won the inaugural IPL season?", k=2)
res_score=vector_store.similarity_search_with_score("who won the inaugural IPL season?", k=2)
print(res_score)


# update existing document
update_doc=Document(page_content="""Sunrisers Hyderabad (SRH) represents Hyderabad in the IPL.
        The team won the IPL championship in 2016. It is known for its aggressive batting approach.
        Players associated with the franchise include David Warner,
        Pat Cummins and Travis Head. Its home ground is Rajiv Gandhi
        International Cricket Stadium.
        """,
        metadata={
            "team": "Sunrisers Hyderabad",
            "short_name": "SRH",
            "captain": "Pat Cummins",
            "category": "team",
            "city": "Hyderabad"
        })

ids=vector_store.get()
print(ids)
#id="b1092ec8-6512-4849-95b6-5d7d972dbf31"

vector_store.update_document(document_id="b1092ec8-6512-4849-95b6-5d7d972dbf31",document=update_doc)

# delete the document
# vector_store.delete(ids=["b1092ec8-6512-4849-95b6-5d7d972dbf31"]) --> delects the document
