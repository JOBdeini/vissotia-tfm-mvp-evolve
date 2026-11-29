from vissotia_mvp.assistant.config import Settings, corpus_directory
from vissotia_mvp.assistant.corpus import build_chunks
from vissotia_mvp.assistant.vectorstore import (
    create_rate_limited_gemini_embeddings,
    create_vector_store,
)


def main() -> None:
    settings = Settings.from_env()
    if settings.chroma_directory.exists() and any(settings.chroma_directory.iterdir()):
        raise SystemExit("El directorio Chroma debe estar vacío. Configura otro CHROMA_DIRECTORY.")
    chunks = build_chunks(corpus_directory())
    create_vector_store(
        chunks,
        embedding=create_rate_limited_gemini_embeddings(settings),
        collection_name=settings.chroma_collection,
        persist_directory=settings.chroma_directory,
    )
    print(f"Índice creado con {len(chunks)} fragmentos aprobados.")


if __name__ == "__main__":
    main()
