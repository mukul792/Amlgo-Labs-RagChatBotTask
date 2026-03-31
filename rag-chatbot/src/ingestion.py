from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    UnstructuredPDFLoader,
    UnstructuredWordDocumentLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import EMBEDDING_MODEL, DB_FAISS_PATH
import re
import os


#LOAD DOCS
def load_documents(path):
    path = os.path.abspath(path)

    print(f"Loading file: {path}")

    try:
        if path.lower().endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")
            docs = loader.load()

        elif path.lower().endswith(".pdf"):
            try:

                loader = PyPDFLoader(path)
                docs = loader.load()
            except Exception:
 
                loader = UnstructuredPDFLoader(path)
                docs = loader.load()

        elif path.lower().endswith(".docx"):
            loader = UnstructuredWordDocumentLoader(path)
            docs = loader.load()

        else:
            raise ValueError(f"Unsupported file type: {path}")

        print("File loaded successfully")
        return docs

    except Exception as e:
        raise RuntimeError(f"Error loading {path}: {e}")


#CLEAN
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


#CHUNKS
def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    return splitter.split_documents(docs)


#EMBEDDINGS
def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )


#VECTOR DB
def create_and_save_db(chunks, embeddings):
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_FAISS_PATH)
    return db


def load_db(embeddings):
    return FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


#INGEST FUNCTION
def run_ingestion():

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")


    files = os.listdir(DATA_DIR)

    if not files:
        raise ValueError("No file found in /data folder")

   
    files_full_path = [os.path.join(DATA_DIR, f) for f in files]
    file_path = max(files_full_path, key=os.path.getmtime)

    print(f"Using file: {os.path.basename(file_path)}")

    docs = load_documents(file_path)

    # clean
    for d in docs:
        d.page_content = clean_text(d.page_content)

    # chunk
    chunks = chunk_documents(docs)

    # embeddings
    embeddings = get_embedding_model()

    # vector DB
    db = create_and_save_db(chunks, embeddings)

    print(f"Ingestion done. Total chunks: {len(chunks)}")

    return db


if __name__ == "__main__":
    run_ingestion()