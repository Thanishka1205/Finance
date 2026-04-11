import logging
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

def query_promise(query_str: str, persist_directory: str = "./chroma_db1"):
    # Load ChromaDB
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # Define generic RAG prompt focusing on Forensic Accountability
    template = """
    You are an expert Forensic Accountability auditor analyzing a company's past promises against actual results.
    Use the following pieces of retrieved context containing extracted promises and follow-up evidence to answer the question.
    If you don't know the answer, or if the context doesn't contain the evidence to confirm if the promise was kept, just say so explicitly. Do not make up information.
    Provide quotes from the context to back up your claims.

    Context:
    {context}

    Question: {question}

    Detailed Audit Report:
    """
    prompt = PromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
        
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("\n--- Running Audit ---")
    response = rag_chain.invoke(query_str)
    print("\n[Audit Result]:\n")
    print(response)
    print("\n---------------------\n")
    
    return response

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        query_promise(sys.argv[1])
    else:
        print("Please provide a query string.")
