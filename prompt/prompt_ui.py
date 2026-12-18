from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

model = ChatOpenAI()

st.header("Assistant")

usr_input = st.text_input("Enter your query: ")

if st.button("Submit"):
    st.text("some random text")
