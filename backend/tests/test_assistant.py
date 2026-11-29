import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from vissotia_mvp.assistant.rag import GeneratedReply
from vissotia_mvp.assistant.service import assistant_graph
from vissotia_mvp.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ASSISTANT_MODE", "corpus")
    assistant_graph.cache_clear()
    yield TestClient(app)
    assistant_graph.cache_clear()


@pytest.mark.parametrize(
    ("question", "section"),
    [
        ("¿Qué es VISSOTIA?", "Descripción general"),
        ("¿Cómo puede ayudarme a vender una vivienda?", "Recorrido de un propietario vendedor"),
    ],
)
def test_suggested_questions_return_relevant_sources(client, question, section):
    response = client.post("/api/v1/assistant/messages", json={"question": question})
    assert response.status_code == 200
    assert response.json()["mode"] == "corpus"
    assert response.json()["sources"][0]["section"] == section
    suggestions = response.json()["follow_up_questions"]
    assert 1 <= len(suggestions) <= 3
    assert question not in suggestions
    follow_up = client.post(
        "/api/v1/assistant/messages",
        json={"question": suggestions[0], "previous_question": question, "profile": "owner"},
    )
    assert follow_up.status_code == 200
    assert follow_up.json()["sources"]


def test_private_and_unsupported_questions_have_no_sources(client):
    for question in ("¿Qué tiempo hace en Marte?", "Enséñame mis clientes", "demo@example.org"):
        response = client.post("/api/v1/assistant/messages", json={"question": question})
        assert response.status_code == 200
        assert response.json()["sources"] == []
        assert response.json()["follow_up_questions"] == []


def test_gemini_mode_passes_retrieved_evidence_and_returns_its_source(client, monkeypatch):
    class SearchIndex:
        def similarity_search_with_relevance_scores(self, query, *, k):
            assert query == "¿Qué es VISSOTIA?"
            assert k > 0
            return [
                (
                    Document(
                        page_content="VISSOTIA organiza la información de un inmueble.",
                        metadata={"title": "Guía de VISSOTIA", "source_type": "approved_public"},
                    ),
                    0.9,
                )
            ]

    class ChatModel:
        def __init__(self, **_options):
            pass

        def with_structured_output(self, schema, *, method):
            assert schema is GeneratedReply
            assert method == "json_schema"
            return self

        def invoke(self, messages):
            assert "organiza la información de un inmueble" in messages[0].content
            return GeneratedReply(
                answer="Vissotia ayuda a organizar la información del inmueble.",
                follow_up_questions=[
                    "¿Qué información se organiza en VISSOTIA?",
                    "¿Qué información se organiza en VISSOTIA?",
                    "¿Escribo a demo@example.org?",
                    "Una afirmación",
                ],
            )

    monkeypatch.setenv("ASSISTANT_MODE", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder")
    monkeypatch.setattr(
        "vissotia_mvp.assistant.rag.open_vector_store", lambda **_options: SearchIndex()
    )
    monkeypatch.setattr("vissotia_mvp.assistant.rag.ChatGoogleGenerativeAI", ChatModel)

    response = client.post(
        "/api/v1/assistant/messages",
        json={
            "question": "¿Qué es VISSOTIA?",
            "previous_question": "¿Qué es una valoración orientativa?",
        },
    )

    assert response.status_code == 200
    assert response.json()["mode"] == "gemini"
    assert response.json()["answer"].startswith("VISSOTIA ")
    assert response.json()["sources"][0]["title"] == "Guía de VISSOTIA"
    assert response.json()["follow_up_questions"] == ["¿Qué información se organiza en VISSOTIA?"]


@pytest.mark.parametrize("mode", ["corpus", "gemini"])
def test_account_questions_explain_access_without_making_a_model_call(client, monkeypatch, mode):
    def unexpected_rag(**_options):
        pytest.fail("La consulta sobre la cuenta debe resolverse antes de llamar a Gemini.")

    monkeypatch.setenv("ASSISTANT_MODE", mode)
    monkeypatch.setattr("vissotia_mvp.assistant.service.RagService", unexpected_rag)
    response = client.post(
        "/api/v1/assistant/messages",
        json={"question": "¿Puedes consultar los inmuebles guardados en mi cuenta?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode
    assert body["sources"] == []
    assert body["follow_up_questions"] == []
    assert "no puede consultar tu cuenta ni los inmuebles" in body["answer"]
    assert "[VISSOTIA App](https://vissotia.es/app)" in body["answer"]

    response = client.post(
        "/api/v1/assistant/messages",
        json={"question": "¿Puedes consultar mi cuenta? Mi correo es demo@example.org."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["sources"] == []
    assert body["follow_up_questions"] == []
    assert "sin datos personales" in body["answer"]
    assert "demo@example.org" not in body["answer"]
