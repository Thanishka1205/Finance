import os
import argparse
import logging
from extractor import run_extraction
from indexer import index_json_to_chroma
from rag_engine import query_promise

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Forensic Accountability & Anomaly Detector: Promise vs Reality")
    parser.add_argument("--extract", action="store_true", help="Extract promises and evidence from PDFs in ./data directory")
    parser.add_argument("--index", action="store_true", help="Index the extracted JSON data into ChromaDB")
    parser.add_argument("--query", type=str, help="Query the RAG engine about a promise")
    
    args = parser.parse_args()
    
    if args.extract:
        print("Starting extraction pipeline...")
        run_extraction()
        
    if args.index:
        print("Starting indexing pipeline...")
        index_json_to_chroma()
        
    if args.query:
        print(f"Querying for: {args.query}")
        query_promise(args.query)

    if not any([args.extract, args.index, args.query]):
        parser.print_help()

if __name__ == "__main__":
    main()
