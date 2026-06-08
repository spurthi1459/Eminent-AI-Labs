import os
import re
import logging
import traceback

from dotenv import load_dotenv

from langchain_core.documents import Document

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_huggingface import (
    HuggingFaceEmbeddings
)

from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq


load_dotenv()

logger = logging.getLogger("rag_pipeline")

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

POLICY_FILE = os.path.join(
    BASE_DIR,
    "hr_policy.txt"
)

FAISS_INDEX_PATH = os.path.join(
    BASE_DIR,
    "faiss_index"
)

# L2 distance threshold (lower = more similar)
# 0.0 = perfect match
# above 1.5 = poor match, return fallback
CONFIDENCE_THRESHOLD = 1.5

VECTORSTORE = None


def build_documents():
    """
    Read HR policy document and create
    metadata-tagged chunks per section.

    Each chunk is tagged with its section name
    to enable metadata filtering and retrieval
    quality debugging in production.
    """

    with open(
        POLICY_FILE,
        "r",
        encoding="utf-8"
    ) as f:
        text = f.read()

    # (?m)^## ensures split only on lines
    # that start with ## — more robust than
    # splitting on ## anywhere in the text
    sections = re.split(
        r"(?m)^## ",
        text
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=[
            "\n## ",
            "\n\n",
            "\n",
            " "
        ]
    )

    documents = []

    for section in sections:

        if not section.strip():
            continue

        lines = section.split("\n")

        section_name = lines[0].strip()

        section_text = "\n".join(
            lines[1:]
        )

        chunks = splitter.split_text(
            section_text
        )

        for chunk in chunks:

            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "section": section_name
                    }
                )
            )

    return documents


def initialize_vectorstore():
    """
    Create or load FAISS vectorstore once.
    Called at app startup via lifespan handler.

    FAISS is used instead of ChromaDB due to
    compatibility issues between langchain-chroma
    1.1.0 and chromadb 1.5.9 on Windows.
    FAISS is stable, lightweight, and does not
    require onnxruntime.
    """

    global VECTORSTORE

    if VECTORSTORE is not None:
        return VECTORSTORE

    logger.info("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    logger.info("Building documents...")

    documents = build_documents()

    logger.info(
        f"Documents created: {len(documents)}"
    )

    if os.path.exists(FAISS_INDEX_PATH):

        logger.info(
            "Loading existing FAISS index..."
        )

        VECTORSTORE = FAISS.load_local(
            FAISS_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

    else:

        logger.info(
            "Creating new FAISS index..."
        )

        VECTORSTORE = FAISS.from_documents(
            documents=documents,
            embedding=embeddings,
        )

        VECTORSTORE.save_local(FAISS_INDEX_PATH)

    logger.info("Vectorstore ready.")

    return VECTORSTORE


def query_rag(question: str):
    """
    Query vector database and generate answer.

    Production Guardrail:
        Uses similarity_search_with_score which
        returns L2 distance (lower = more similar).
        0.0 = perfect match.
        If top chunk score exceeds CONFIDENCE_THRESHOLD
        (1.5), a fallback response is returned instead
        of passing low-quality context to the LLM.

        This prevents hallucination when the retriever
        fetches semantically unrelated chunks — e.g.
        Sick Leave chunks returned for a Maternity
        Leave question.
    """

    try:

        vectorstore = initialize_vectorstore()

        logger.info(
            f"Question received: {question}"
        )

        # similarity_search_with_score on FAISS
        # returns L2 distance — lower = more similar
        # 0.0 = perfect match, > 1.5 = poor match
        results = vectorstore.similarity_search_with_score(
            question,
            k=3
        )

        logger.info(
            f"Retrieved {len(results)} chunks"
        )

        if not results:

            logger.warning(
                "No results returned from vectorstore."
            )

            return {
                "answer": "No information found.",
                "sources": []
            }

        top_doc, top_score = results[0]

        logger.info(
            f"Top chunk section : "
            f"{top_doc.metadata.get('section')}"
        )

        logger.info(
            f"Top L2 distance   : {top_score:.4f} "
            f"(lower = more similar)"
        )

        # Guardrail — if L2 distance is too high
        # retriever is not confident enough.
        # Return fallback instead of risking
        # hallucination from irrelevant context.
        if top_score > CONFIDENCE_THRESHOLD:

            logger.warning(
                f"L2 distance {top_score:.4f} above "
                f"threshold {CONFIDENCE_THRESHOLD}. "
                f"Returning fallback response."
            )

            return {
                "answer": (
                    "I don't have enough information "
                    "to answer this question confidently."
                ),
                "sources": []
            }

        context = "\n\n".join(
            [
                doc.page_content
                for doc, _
                in results
            ]
        )

        logger.info(
            f"Context length: {len(context)} chars"
        )

        groq_key = os.getenv("GROQ_API_KEY")

        if not groq_key:
            raise ValueError(
                "GROQ_API_KEY not found in .env"
            )

        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=groq_key,
            temperature=0
        )

        prompt = f"""
You are an HR policy assistant.

Answer ONLY using the supplied context.

If the answer is not present in the context,
respond with:
'I do not have enough information.'

Context:
{context}

Question:
{question}
"""

        logger.info("Calling Groq LLM...")

        response = llm.invoke(prompt)

        logger.info("Groq response received.")

        answer = response.content

        sources = [
            {
                "section": doc.metadata.get(
                    "section",
                    "Unknown"
                ),
                "score": round(float(score), 4)
            }
            for doc, score in results
        ]

        return {
            "answer": answer,
            "sources": sources
        }

    except Exception as e:

        logger.error(
            f"Error in query_rag: {str(e)}"
        )

        traceback.print_exc()

        return {
            "answer": f"Error: {str(e)}",
            "sources": []
        }