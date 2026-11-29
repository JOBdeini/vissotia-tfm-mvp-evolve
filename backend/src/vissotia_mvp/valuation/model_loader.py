import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib


class ModelArtifactError(RuntimeError):
    """El artefacto no existe, está alterado o no puede cargarse."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=8)
def load_verified_model(artifact_uri: str, expected_sha256: str) -> Any:
    path = Path(artifact_uri)
    if not path.is_file():
        raise ModelArtifactError(f"No existe el artefacto local: {path}.")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ModelArtifactError("El hash del artefacto no coincide con el registro aprobado.")
    try:
        return joblib.load(path)
    except Exception as exc:  # pragma: no cover - depende del runtime binario
        raise ModelArtifactError("No se pudo cargar el artefacto aprobado.") from exc
