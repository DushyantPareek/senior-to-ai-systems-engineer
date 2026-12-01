from typing import Literal

from pydantic import BaseModel, Field


class SupportTicket(BaseModel):
    category: Literal[
        "authentication",
        "billing",
        "technical",
        "other"
    ]

    priority: Literal[
        "low",
        "medium",
        "high"
    ]

    summary: str = Field(
        description="A concise summary of the customer's issue."
    )