import argparse
import os
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import requests


def extract_subject_and_topic(page_text: str):
    """Extract the Subject and Topic headers from the top of a B.Tech CSE book page."""
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    # Remove running header/footer noise
    filtered = [
        line
        for line in lines
        if not line.startswith("B.Tech CSE (Data Science + AI)")
        and not re.match(r"^Page \d+$", line)
        and line != "Questions and Answers"
        and line != "— End of topic —"
    ]
    subject = filtered[0] if len(filtered) > 0 else "General"
    topic = filtered[1] if len(filtered) > 1 and not filtered[1].startswith("Q.") else ""
    return subject, topic


def load_and_chunk_btech_pdf(pdf_source: Path):
    if pdf_source.is_file():
        if pdf_source.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {pdf_source}")
        pdf_files = [pdf_source]
    elif pdf_source.is_dir():
        pdf_files = sorted(
            (
                path
                for path in pdf_source.rglob("*")
                if path.is_file() and path.suffix.lower() == ".pdf"
            ),
            key=lambda path: str(path).lower(),
        )
    else:
        raise FileNotFoundError(f"PDF source does not exist: {pdf_source}")

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {pdf_source}")

    qa_chunks = []
    total_pages = 0

    for pdf_path in pdf_files:
        print(f"Loading document: {pdf_path}")
        try:
            pdf_pages = PyPDFLoader(str(pdf_path)).load()
            for page_doc in pdf_pages:
                raw_text = page_doc.page_content.strip()
                if not raw_text:
                    continue

                total_pages += 1
                page_num = page_doc.metadata.get("page", 0) + 1
                subject, topic = extract_subject_and_topic(raw_text)

                # Clean footer and topic end markers
                cleaned_text = re.sub(
                    r"B\.Tech CSE \(Data Science \+ AI\).*?Page \d+",
                    "",
                    raw_text,
                )
                cleaned_text = cleaned_text.replace("— End of topic —", "").strip()

                # Split individual 'Q. ... Answer: ...' blocks
                parts = re.split(r"\n(?=Q\.\s)", cleaned_text)
                for part in parts:
                    part = part.strip()
                    if not part.startswith("Q."):
                        continue

                    header = f"Subject: {subject}" + (f" | Topic: {topic}" if topic else "")
                    enriched_content = f"{header}\n{part}"

                    qa_chunks.append(
                        Document(
                            page_content=enriched_content,
                            metadata={
                                "source_file": pdf_path.name,
                                "page_num": page_num,
                                "subject": subject,
                                "topic": topic,
                            },
                        )
                    )
        except Exception as exc:
            print(f"Skipping {pdf_path.name}: {exc}")

    if not qa_chunks:
        raise RuntimeError("No Q&A pairs could be extracted from the PDF.")

    print(
        f"Loaded {total_pages} non-empty page(s) and extracted "
        f"{len(qa_chunks)} individual Q&A pair(s)."
    )
    return qa_chunks


def build_rag_chain(chunks, api_key: str):
    print("Creating embeddings and indexing Q&A pairs into Qdrant...")
    embeddings = FastEmbedEmbeddings()
    client = QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="btech_cse_qa",
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name="btech_cse_qa",
        embedding=embeddings,
    )
    vectorstore.add_documents(chunks)
    print("Indexing complete!")

    llm = ChatNVIDIA(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        nvidia_api_key=api_key,
        temperature=0.1,
        max_completion_tokens=1024,
    )
    llm._client.timeout = 180

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a B.Tech CSE (Data Science + AI) exam study assistant. "
                "Answer the student's question based ONLY on the provided Q&A context.\n"
                "Rules:\n"
                "1. Provide a clear, exam-friendly answer matching the book's explanation.\n"
                "2. Always cite the Subject, Topic, and Page number at the end of your answer.\n"
                "3. If the question is not covered in the retrieved context, say: "
                "'This topic was not found in the provided PDF.'\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    rag_chain = prompt | llm | StrOutputParser()
    return retriever, rag_chain


def query_rag(question: str, retriever, rag_chain):
    print("\n" + "=" * 60)
    print(f"Query: {question}")
    print("=" * 60)

    retrieved_documents = retriever.invoke(question)
    print(f"\nRetrieved {len(retrieved_documents)} relevant Q&A chunk(s):")

    formatted_chunks = []
    for index, document in enumerate(retrieved_documents, start=1):
        source_file = document.metadata.get("source_file", "Unknown")
        page_num = document.metadata.get("page_num", "Unknown")
        subject = document.metadata.get("subject", "Unknown")
        topic = document.metadata.get("topic", "")
        content = document.page_content.strip()
        preview = content.replace("\n", " ")[:130]

        print(f" [{index}] {subject} - {topic} (Page {page_num}): {preview}...")
        formatted_chunks.append(
            f"[File: {source_file} | Page: {page_num}]\n{content}"
        )

    context = "\n\n---\n\n".join(formatted_chunks)
    print("\nGenerating exam-friendly answer...")

    for attempt in range(1, 4):
        try:
            response = rag_chain.invoke(
                {"context": context, "question": question}
            )
            break
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt == 3:
                raise RuntimeError(
                    "The NVIDIA API did not respond after 3 attempts. "
                    "Check your internet connection and API key."
                ) from exc
            print(f"API attempt {attempt} timed out; retrying...")
            time.sleep(5)

    print("\nAnswer:")
    print(response)
    print("=" * 60)
    return response


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    load_dotenv(script_dir / ".env")
    load_dotenv(project_dir / ".env")
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Answer B.Tech CSE (Data Science + AI) questions from the Q&A PDF."
    )
    parser.add_argument(
        "pdf_source",
        nargs="?",
        default=str(project_dir),
        help="Path to the B.Tech CSE PDF file or folder.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Question to ask. Omit for interactive study mode.",
    )
    args = parser.parse_args()

    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        parser.exit(
            2,
            "Error: NVIDIA_API_KEY is not set.\n"
            f"Add NVIDIA_API_KEY=your_key to {script_dir / '.env'}\n",
        )

    pdf_source = Path(args.pdf_source).expanduser().resolve()
    qa_chunks = load_and_chunk_btech_pdf(pdf_source)
    retriever, rag_chain = build_rag_chain(qa_chunks, api_key)

    if args.question:
        query_rag(args.question, retriever, rag_chain)
    else:
        print("\nB.Tech CSE Study Assistant Ready! Ask a question (type 'exit' to quit).")
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                query_rag(question, retriever, rag_chain)