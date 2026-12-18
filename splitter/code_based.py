from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text = """
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
import pandas as pd

class DataProcessor:

    def __init__(self, file_path):
        self.file_path = file_path

    def load_data(self):
        df = pd.read_csv(self.file_path)
        return df

    def clean_data(self, df):
        df = df.drop_duplicates()
        df = df.dropna()
        return df

    def get_summary(self, df):
        return df.describe()


def main():
    processor = DataProcessor("data.csv")

    df = processor.load_data()
    df = processor.clean_data(df)

    summary = processor.get_summary(df)

    print(summary)


if __name__ == "__main__":
    main()
"""

# Create a Python code splitter
splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=200,
    chunk_overlap=0
)

chunks = splitter.split_text(text)

print(len(chunks))
for chunk in chunks:
    print("*"*25)
    print(chunk)