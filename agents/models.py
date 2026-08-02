from typing import Optional
from pydantic import BaseModel, Field, field_validator


class QueryIntent(BaseModel):
    metric: str = Field(
        description="Exact DB column name to rank or filter by. Examples: roe_ttm, beta, pe_ttm, roce_ttm, roa_ttm, market_cap, pbv_ttm"
    )
    filter: Optional[str] = Field(
        default=None,
        description="SQL WHERE clause fragment to apply. Examples: \"sector = 'Technology'\", \"beta < 1.0\". Use null if no filter applies."
    )
    limit: int = Field(
        default=5,
        description="Number of results to return as an integer. Default is 5 unless user specifies otherwise."
    )
    time_period: str = Field(
        default="current",
        description="'current' for TTM metrics, or a year string '2021', '2022', '2023', '2024', '2025' for historical."
    )
    sort_order: str = Field(
        default="DESC",
        description="'DESC' for highest first (default), 'ASC' for lowest first. Use ASC when user says 'lowest', 'cheapest', 'least', 'minimum', 'most undervalued'."
    )
    needs_clarification: bool = Field(
        description="Boolean true if the query is ambiguous or missing a key metric, false if intent is clear."
    )
    clarification_question: str = Field(
        description="A specific focused question to ask the user if needs_clarification is true. Empty string if needs_clarification is false."
    )

    @field_validator("sort_order", mode="before")
    @classmethod
    def coerce_sort_order(cls, v):
        if isinstance(v, str) and v.strip().upper() in ("ASC", "DESC"):
            return v.strip().upper()
        return "DESC"

    @field_validator("needs_clarification", mode="before")
    @classmethod
    def coerce_bool(cls, v):
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        return v

    @field_validator("limit", mode="before")
    @classmethod
    def coerce_int(cls, v):
        if isinstance(v, str):
            return int(v.strip())
        return v

    @field_validator("filter", mode="before")
    @classmethod
    def coerce_null_filter(cls, v):
        if isinstance(v, str) and v.strip().lower() in ("null", "none", ""):
            return None
        return v


class SQLOutput(BaseModel):
    thought: str = Field(description="Step-by-step reasoning before writing the SQL query")
    sql: str = Field(description="A valid SQLite SELECT statement only. Never use DROP, DELETE, UPDATE, or INSERT.")
    explanation: str = Field(description="Plain English explanation of what the SQL retrieves and why")


class SummaryOutput(BaseModel):
    summary: str = Field(description="A concise human-readable summary of the stock analysis results, under 150 words")
