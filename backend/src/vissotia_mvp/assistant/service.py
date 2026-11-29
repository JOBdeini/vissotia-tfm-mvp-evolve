import os
import re
import unicodedata
from functools import lru_cache
from typing import Literal

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from vissotia_mvp.assistant.config import Settings, corpus_directory
from vissotia_mvp.assistant.corpus import build_chunks
from vissotia_mvp.assistant.rag import RagService, _source_type_allowed
from vissotia_mvp.assistant.routing import classify_route, is_bare_confirmation, is_bare_refusal
from vissotia_mvp.assistant.state import SourceItem, UserProfile
from vissotia_mvp.assistant.vectorstore import public_sources

NO_EVIDENCE = "No encuentro información pública suficiente. Prueba a reformular la pregunta."
PRIVATE_DATA = re.compile(
    r"\b[^\s@]+@[^\s@]+\.[^\s@]+|(?<!\w)(?:\+?\d[ .()-]*){9,}(?!\w)", re.I
)
STOPWORDS = set(
    "a al con como cual de del el ella en es esa ese esto ha la las le lo los me mi "
    "o para por puede puedo que se sobre su sus te tu un una y vissotia".split()
)


CORPUS_FOLLOW_UPS = {
    "vissotia_01_que_es": (
        ("Qué significa IA contextual", "¿Qué significa IA contextual en VISSOTIA?"),
        ("Qué significa Single Source of Truth", "¿Qué significa Single Source of Truth?"),
        ("", "¿Cómo puede ayudarme VISSOTIA a vender una vivienda?"),
    ),
    "vissotia_02_funcionalidades": (
        ("Valoración asistida por IA", "¿Cómo funciona la valoración asistida por IA?"),
        ("Gestión documental y contexto común", "¿Cómo se organiza la documentación en VISSOTIA?"),
        ("Seguimiento operativo", "¿Cómo funciona el seguimiento operativo en VISSOTIA?"),
    ),
    "vissotia_04_onboarding_particulares_inversores": (
        (
            "2. Reunir los datos básicos de la vivienda",
            "¿Qué datos básicos debo reunir sobre la vivienda?",
        ),
        ("4. Comprender una valoración orientativa", "¿Qué significa una valoración orientativa?"),
        ("", "¿Qué es un Proyecto Vivo en VISSOTIA?"),
    ),
    "vissotia_10_candidatura_fotocasa_pro_2026": (
        ("Qué es un Proyecto Vivo en VISSOTIA", "¿Qué es un Proyecto Vivo en VISSOTIA?"),
        (
            "Cómo se usa la IA contextual durante una venta",
            "¿Cómo se usa la IA contextual durante una venta?",
        ),
        (
            "Cuánto cuesta VISSOTIA según la primera propuesta comercial",
            "¿Cuánto cuesta VISSOTIA?",
        ),
    ),
}


class AssistantState(TypedDict, total=False):
    question: str
    previous_question: str | None
    profile: UserProfile
    answer: str
    sources: list[SourceItem]
    follow_up_questions: list[str]
    mode: Literal["corpus", "gemini"]


def words(value: str) -> set[str]:
    normalized = unicodedata.normalize("NFKD", value.lower()).encode("ascii", "ignore").decode()
    return {
        word.removesuffix("s")
        for word in re.findall(r"[a-z]{3,}", normalized)
        if word not in STOPWORDS
    }


def follow_up_questions(candidates: list[str], *asked: str) -> list[str]:
    seen = {frozenset(words(question)) for question in asked}
    suggestions = []
    for candidate in candidates:
        question = " ".join(candidate.split())
        topic = frozenset(words(question))
        if (
            question.startswith("¿")
            and question.endswith("?")
            and len(question) <= 130
            and not PRIVATE_DATA.search(question)
            and topic
            and topic not in seen
        ):
            suggestions.append(question)
            seen.add(topic)
    return suggestions[:3]


@lru_cache
def approved_chunks():
    chunks = build_chunks(corpus_directory())
    return [(chunk, words(chunk.page_content)) for chunk in chunks]


def search_corpus(query: str) -> dict:
    tokens = words(query)
    preferred_section = ""
    if re.fullmatch(r"[¿?¡! .]*qu[eé] es vissotia[?!. ]*", query, flags=re.I):
        preferred_section = "Descripción general"
    elif re.search(r"\b(ayud\w*|prepar\w*)\b.*\b(venta|vender)\b", query, re.I):
        preferred_section = "Recorrido de un propietario vendedor"
    matches = [
        (len(tokens & terms) + 10 * (chunk.metadata.get("header_2") == preferred_section), chunk)
        for chunk, terms in approved_chunks()
        if _source_type_allowed(query, str(chunk.metadata["source_type"]))
    ]
    score, chunk = max(matches, key=lambda item: item[0])
    if score < min(2, max(1, len(tokens))):
        return {"answer": NO_EVIDENCE, "sources": []}
    excerpt = chunk.page_content.partition("\n\n")[2] or chunk.page_content
    prefix = "Ejemplo simulado.\n\n" if chunk.metadata["is_synthetic"] else ""
    recommendations = CORPUS_FOLLOW_UPS.get(chunk.metadata["document_id"], ())
    return {
        "answer": prefix + excerpt,
        "sources": public_sources([chunk]),
        "follow_up_questions": [
            question
            for section, question in recommendations
            if section != chunk.metadata.get("header_2")
        ],
    }


@lru_cache
def assistant_graph():
    settings = Settings.from_env()
    mode = os.getenv("ASSISTANT_MODE", "corpus")
    if mode not in {"corpus", "gemini"}:
        raise ValueError("ASSISTANT_MODE debe ser corpus o gemini.")

    @lru_cache
    def rag():
        return RagService(settings=settings)

    def answer(state: AssistantState) -> dict:
        question = state["question"]
        previous = state.get("previous_question") or ""
        route = classify_route(question)
        result: dict = {"sources": [], "mode": mode, "follow_up_questions": []}
        if PRIVATE_DATA.search(question):
            return {
                **result,
                "answer": "Este asistente explica VISSOTIA con fuentes públicas. "
                "Reformula tu consulta sin datos personales ni referencias a cuentas privadas.",
            }
        if route == "safe_response":
            return {
                **result,
                "answer": "El asistente público no puede consultar tu cuenta ni los inmuebles "
                "guardados en ella. Para ver tus inmuebles, inicia sesión en "
                "[VISSOTIA App](https://vissotia.es/app).",
            }
        if route == "general" or is_bare_refusal(question):
            return {
                **result,
                "answer": "Puedo explicarte qué es VISSOTIA y cómo ayuda a preparar una venta.",
            }
        if is_bare_confirmation(question):
            return {**result, "answer": "¿Qué parte de VISSOTIA te gustaría explorar?"}
        if (
            previous
            and len(words(question)) <= 2
            and not re.search(r"\bvissotia\b", question, re.I)
            and not PRIVATE_DATA.search(previous)
            and classify_route(previous) != "safe_response"
        ):
            query = f"{previous}\nPregunta de seguimiento: {question}"
        else:
            query = question
        if mode == "corpus":
            result.update(search_corpus(query))
        else:
            response = rag().answer(query=query, profile=state["profile"])
            result.update(
                answer=response.text,
                sources=response.sources,
                follow_up_questions=response.follow_up_questions,
            )
        result["follow_up_questions"] = follow_up_questions(
            result["follow_up_questions"], question, previous
        )
        return result

    graph = StateGraph(AssistantState)
    graph.add_node("answer", answer)
    graph.add_edge(START, "answer")
    graph.add_edge("answer", END)
    return graph.compile()
