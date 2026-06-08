import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from rag_pipeline import initialize_vectorstore
from rag_pipeline import query_rag


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing vector database...")
    initialize_vectorstore()
    logger.info("Startup complete.")
    yield


app = FastAPI(
    title="HR Policy Assistant",
    version="1.0.0",
    lifespan=lifespan
)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def root():
    return {
        "message": "HR Policy Assistant API"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/ask-hr")
def ask_hr(request: QuestionRequest):
    return query_rag(request.question)