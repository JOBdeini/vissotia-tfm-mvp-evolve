import logging
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from vissotia_mvp.assistant.service import assistant_graph
from vissotia_mvp.assistant.state import SourceItem, UserProfile

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/assistant", tags=["assistant"])
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class AssistantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    previous_question: Question | None = None
    profile: UserProfile = "owner"


class AssistantResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    follow_up_questions: list[str] = Field(default_factory=list)
    mode: Literal["corpus", "gemini"]


@router.post("/messages", response_model=AssistantResponse)
def send_message(payload: AssistantRequest) -> AssistantResponse:
    try:
        state = assistant_graph().invoke(payload.model_dump())
        return AssistantResponse.model_validate(state)
    except Exception as exc:
        logger.warning("Servicio del asistente no disponible (%s)", type(exc).__name__)
        raise HTTPException(503, "El asistente no está disponible en este momento.") from None
