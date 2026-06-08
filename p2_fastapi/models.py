from pydantic import BaseModel


class FlaggedTransaction(BaseModel):
    user: str
    amount: float
    status: str


class AnalysisResponse(BaseModel):
    flagged_users: list[FlaggedTransaction]
    count: int