from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text = """
Text-structured splitting in LangChain
Text-structured splitting means dividing a document into chunks based on its structure, such as paragraphs, sentences, headings, or sections, rather than splitting it at a fixed character length.

In LangChain, you can use RecursiveCharacterTextSplitter for general text and MarkdownHeaderTextSplitter for Markdown documents.
1. RecursiveCharacterTextSplitter
This splitter tries to preserve the natural structure of the text by splitting at paragraphs, then lines, then spaces, and finally individual characters if necessary.
from langchain_text_splitters import RecursiveCharacterTextSplittertext

How it works
- First, it tries to split at paragraph boundaries (\n\n).
- If a paragraph is too long, it tries line breaks (\n).
- If a line is too long, it tries spaces.
- If a section is still too long, it splits at individual characters.
It is a good default for general text documents used in RAG.
"""

# Create a Markdown splitter
splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=300,
    chunk_overlap=0
)

chunks = splitter.split_text(text)

print(len(chunks))
for chunk in chunks:
    print("*"*25)
    print(chunk)