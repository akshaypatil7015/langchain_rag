import os

os.environ["USER_AGENT"] = "Mozilla/5.0 LangChainLearning/1.0"

from langchain_community.document_loaders import WebBaseLoader

url = "https://www.flipkart.com/samsung-galaxy-book4-edge-series-copilot-ai-pc-full-metal-chasis-snapdragon-x-16-gb-512-gb-ssd-windows-11-home-np750xqb-ka1in-thin-light-laptop/p/itm1d61ec8d90cc7?pid=COMHE4ATFWNVHXHS&lid=LSTCOMHE4ATFWNVHXHSIHS0FO&marketplace=FLIPKART&pageUID=1796273930671"

loader = WebBaseLoader(url)

docs = loader.load()

print(len(docs))


