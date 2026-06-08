import asyncio

from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File
from fastapi import HTTPException

from processor import TransactionProcessor
from log_config import setup_logging   # renamed from logger
from log_config import get_logger      # renamed from logger
from models import AnalysisResponse

# Configure logging once at startup before anything else runs
setup_logging()

app = FastAPI(
    title="Transaction Log Analyzer API",
    version="1.0.0"
)

logger = get_logger()
processor = TransactionProcessor()


@app.get("/")
async def home():
    return {
        "message": "Transaction Log Analyzer API"
    }


@app.post(
    "/analyze-logs",
    response_model=AnalysisResponse
)
async def analyze_logs(
    file: UploadFile = File(...)
):

    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only .csv files are accepted"
        )

    try:

        # Offload blocking file I/O to a thread pool so the
        # async event loop is not blocked during large file reads
        flagged_users = await asyncio.to_thread(
            processor.process_file,
            file.file
        )

        return AnalysisResponse(
            flagged_users=flagged_users,
            count=len(flagged_users)
        )

    except Exception as e:

        logger.exception(
            f"Failed to process file: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to process log file"
        )