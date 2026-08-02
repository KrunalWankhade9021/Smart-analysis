from typing import Optional
from pydantic import BaseModel, Field


class QueryIntent(BaseModel):
    metric: str = Field(
        description="Exact DB column name to rank or filter by. Examples: roe_ttm, beta, pe_ttm, roce_ttm, roa_ttm, market_cap, pbv_ttm"
    )
    filter: Optional[str] = Field(
        default=None,
        description="SQL WHERE clause fragment to apply. Examples: \"sector = 'Technology'\", \"beta < 1.0\". None if no filter."
    )
    limit: int = Field(
        default=5,
        description="Number of results to return. Default 5 unless user specifies otherwise."
    )
    time_period: str = Field(
        default="current",
        description="'current' for TTM metrics, or a year string '2021', '2022', '2023', '2024', '2025' for historical."
    )
    needs_clarification: bool = Field(
        description="True if the query is ambiguous, vague, or missing a key metric. False if intent is clear."
    )
    clarification_question: str = Field(
        description="A specific, focused question to ask the user if needs_clarification is True. Empty string if needs_clarification is False."
    )
