import os
import re
import json
import logging
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from schema import ExtractionResult, PromiseEvidence
from typing import List
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_and_split_documents(data_dir: str = "./data", chunk_size: int = 3000, chunk_overlap: int = 300):
    """
    Loads all PDF documents from the specified directory and splits them into chunks.
    """
    if not os.path.exists(data_dir):
        logger.error(f"Data directory '{data_dir}' not found.")
        return []

    docs = []
    for file in sorted(os.listdir(data_dir)):
        if file.lower().endswith(".pdf"):
            file_path = os.path.join(data_dir, file)
            logger.info(f"Loading {file_path}...")
            loader = PyPDFLoader(file_path)
            docs.extend(loader.load())

    if not docs:
        logger.warning(f"No PDFs found in {data_dir}.")
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    splits = text_splitter.split_documents(docs)
    logger.info(f"Generated {len(splits)} chunks from PDFs.")
    return splits


def extract_promises_from_chunks(chunks: List, output_file: str = "extracted_data.json") -> List[PromiseEvidence]:
    """
    Uses Groq (llama3-70b-8192) via plain JSON mode to extract promises, targets,
    and evidence from text chunks. Uses JSON mode instead of tool-calling to avoid
    Groq's tool_use_failed errors.
    """
    # Use JSON mode with gpt-4.1-nano — fast, cheap, great for structured extraction
    llm = ChatOpenAI(
        model="gpt-4.1-nano",
        temperature=0,
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    # Load existing data to resume from where we left off
    all_promises: List[PromiseEvidence] = []
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                existing = json.load(f)
                all_promises = [PromiseEvidence(**item) for item in existing]
                logger.info(f"Resumed from existing file: {len(all_promises)} promises already extracted.")
        except Exception:
            logger.warning("Could not resume from existing file. Starting fresh.")

    keywords = ["promise", "target", "goal", "expect", "will", "aim", "plan",
                "future", "commitment", "risk", "compliance", "strategy",
                "renewable", "sustain", "environmental", "patent", "research"]

    logger.info(f"Starting extraction on {len(chunks)} chunks...")

    for i, chunk in enumerate(chunks):
        text_lower = chunk.page_content.lower()
        if not any(k in text_lower for k in keywords):
            continue

        source_doc = chunk.metadata.get('source', 'Unknown')
        page = chunk.metadata.get('page', 'Unknown')

        year_guess = "Unknown"
        year_match = re.search(r'(201[5-9]|202[0-9])', source_doc)
        if year_match:
            year_guess = year_match.group(1)

        prompt = f"""You are an expert financial and corporate auditor.

Your task is to extract forward-looking promises, commitments, targets or goals from the text below.
Also extract evidence of whether PAST promises were kept.

Return a valid JSON object in EXACTLY this format:
{{
  "promises": [
    {{
      "year_made": <integer year, e.g. {year_guess if year_guess != "Unknown" else 2020}>,
      "topic": "<Finance | Environment | Strategy | Compliance | Research | Other>",
      "promise_statement": "<the exact promise or target made>",
      "target_year": <integer target year or null>,
      "evidence_statement": "<evidence of whether the promise was kept, or null>",
      "status": "<Achieved | Missed | In Progress | Unknown>",
      "source_context": "<short verbatim snippet from the text>"
    }}
  ]
}}

RULES:
- If there are NO promises, targets, or evidence in this text, return: {{"promises": []}}
- Do NOT add any explanation outside the JSON.
- Do NOT wrap the JSON in markdown code blocks.
- Return ONLY the raw JSON object.

Document: {os.path.basename(source_doc)} | Estimated Year: {year_guess} | Page: {page}

TEXT:
{chunk.page_content}
"""

        max_retries = 4
        for attempt in range(max_retries):
            try:
                response = llm.invoke([HumanMessage(content=prompt)])
                raw = response.content.strip()

                # Strip accidental markdown code fences if present
                if raw.startswith("```"):
                    raw = re.sub(r"^```[a-z]*\n?", "", raw)
                    raw = re.sub(r"\n?```$", "", raw)

                parsed = json.loads(raw)
                for item in parsed.get("promises", []):
                    try:
                        all_promises.append(PromiseEvidence(**item))
                    except Exception as ve:
                        logger.warning(f"Skipping malformed promise in chunk {i}: {ve}")

                # Save progress after every successful chunk
                with open(output_file, 'w') as f:
                    json.dump([p.model_dump() for p in all_promises], f, indent=4)

                if i % 10 == 0:
                    logger.info(f"Processed {i}/{len(chunks)} chunks | Total promises: {len(all_promises)}")

                time.sleep(1)  # Light throttle — OpenAI limits are generous
                break  # Success

            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "Too Many Requests" in error_str:
                    retry_after_match = re.search(r'Please try again in (\d+\.?\d*)s', error_str)
                    wait = float(retry_after_match.group(1)) + 2 if retry_after_match else 20
                    logger.warning(f"Rate limit on chunk {i}. Waiting {wait:.0f}s (attempt {attempt+1}/{max_retries})")
                    time.sleep(wait)
                elif "503" in error_str or "502" in error_str:
                    logger.warning(f"OpenAI server error on chunk {i}. Retrying in 5s...")
                    time.sleep(5)
                else:
                    logger.error(f"Chunk {i} failed (non-retryable): {e}")
                    break

    return all_promises


def run_extraction(output_file: str = "extracted_data.json"):
    chunks = load_and_split_documents()
    if not chunks:
        logger.error("No chunks to process. Exiting extraction.")
        return

    promises = extract_promises_from_chunks(chunks, output_file=output_file)
    logger.info(f"Extraction complete. Total promises saved: {len(promises)} → {output_file}")


if __name__ == "__main__":
    run_extraction()
