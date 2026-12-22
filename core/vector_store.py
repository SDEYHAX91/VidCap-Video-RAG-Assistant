from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_cohere import CohereEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript_minilm"
load_dotenv()

EMBEDDINGS = CohereEmbeddings(
    model="embed-v5.0-fast"
)


def build_vector_store(transcript : str)->Chroma:
    print("Building vector Store")
    splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
    chunks = splitter.split_text(transcript)
    docs = [Document(page_content=chunk, metadata = {'chunk_index' : i}) for i,chunk in enumerate(chunks)]
    vector_store = Chroma.from_documents(
        documents= docs,
        embedding=EMBEDDINGS,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR)
    return vector_store


def load_vector_store() ->Chroma:
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=EMBEDDINGS,
        persist_directory=CHROMA_DIR)
    return vector_store


def get_retriever(vector_store : Chroma, k :int = 4):
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {"k":k})
