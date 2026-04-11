import json
import logging
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError
from schema import PromiseEvidence
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def load_extracted_data(json_file: str = "extracted_data.json"):
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
            # Parse back into pydantic objects to ensure schema
            promises = [PromiseEvidence(**item) for item in data]
            return promises
    except Exception as e:
        logger.error(f"Error loading {json_file}: {e}")
        return []

def index_json_to_chroma(
    json_file: str = "extracted_data.json",
    persist_directory: str = "./chroma_db1",
    chunk_size: int = 512,
    chunk_overlap: int = 64
):
    promises = load_extracted_data(json_file)
    if not promises:
        logger.error("No valid promises to index.")
        return

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n", ". ", " ", ""]
    )

    docs = []
    for p in promises:
        # Build the full text content for this promise
        page_content = (
            f"Topic: {p.topic}\n"
            f"Year Made: {p.year_made}\n"
            f"Promise: {p.promise_statement}\n"
            f"Target Year: {p.target_year}\n"
            f"Status: {p.status}\n"
            f"Evidence: {p.evidence_statement}\n"
            f"Source: {p.source_context}"
        )

        metadata = {
            "year_made": p.year_made,
            "topic": p.topic,
            "status": p.status if p.status else "Unknown",
            "source_context": p.source_context
        }
        # Filter None values from metadata (ChromaDB doesn't allow None)
        metadata = {k: v for k, v in metadata.items() if v is not None}

        # Split this promise's text into overlapping chunks
        splits = text_splitter.create_documents(
            texts=[page_content],
            metadatas=[metadata]
        )
        docs.extend(splits)

    logger.info(f"Splitting produced {len(docs)} chunks from {len(promises)} promises (chunk_size={chunk_size}, overlap={chunk_overlap})")
    logger.info("Indexing into ChromaDB...")

    # Initialize the Vector Store
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_directory
    )

    logger.info(f"Successfully indexed and persisted ChromaDB to {persist_directory}")
    return vectorstore

if __name__ == "__main__":
    index_json_to_chroma()
