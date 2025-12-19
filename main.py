from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores.chroma import Chroma

from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings()

text_splitter = CharacterTextSplitter(separator="\n", chunk_size=200, chunk_overlap=0) 


loader = TextLoader("facts.txt")
documents = loader.load_and_split(
    text_splitter=text_splitter
)

db = Chroma.from_documents(documents, embedding=embeddings, persist_directory="emb")

results = db.similarity_search_with_score(
    "What is an interesting fact about the English language?",
)

for r in results:
    print("\n---\n")
    print(r)