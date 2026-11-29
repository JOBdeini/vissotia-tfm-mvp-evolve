import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ModelScope = Literal["municipality", "group", "global", "baseline"]


@dataclass(frozen=True, slots=True)
class RegisteredModel:
    model_id: str
    family: str
    version: str
    scope: ModelScope
    covered_municipalities: frozenset[str]
    approved: bool
    artifact_uri: str
    artifact_sha256: str
    interval_log_quantile: float
    interval_nominal_coverage: float
    interval_observed_coverage: float


class ModelRegistry:
    """Registro mínimo en memoria; MLflow podrá implementar esta interfaz más adelante."""

    def __init__(
        self,
        models: list[RegisteredModel] | None = None,
        *,
        municipal_routes: tuple[tuple[str, str, str], ...] = (),
        evaluation_reference_model_id: str | None = None,
    ) -> None:
        self._models = tuple(models or [])
        if len({model.model_id for model in self._models}) != len(self._models):
            raise ValueError("El registro contiene identificadores de modelo repetidos.")
        self.municipal_routes = municipal_routes
        self.evaluation_reference_model_id = evaluation_reference_model_id

    def approved_models(self) -> tuple[RegisteredModel, ...]:
        return tuple(model for model in self._models if model.approved)

    def evaluation_reference(self) -> RegisteredModel:
        approved = self.approved_models()
        if self.evaluation_reference_model_id is None and len(approved) == 1:
            return approved[0]
        for model in approved:
            if model.model_id == self.evaluation_reference_model_id:
                return model
        raise ValueError(
            "El registro debe declarar un modelo aprobado de referencia para evaluación."
        )

    @classmethod
    def from_json(cls, path: Path, *, artifact_override: Path | None = None) -> "ModelRegistry":
        raw = json.loads(path.read_text(encoding="utf-8"))
        models = []
        entries = raw.get("models", [])
        override_model_id = raw.get("artifact_override_model_id")
        if override_model_id is None and len(entries) == 1:
            override_model_id = entries[0]["model_id"]
        for item in entries:
            artifact_path = Path(item["artifact_uri"])
            if artifact_override is not None and item["model_id"] == override_model_id:
                artifact_path = artifact_override
            elif not artifact_path.is_absolute():
                base = path.parent.parent if artifact_path.parts[0] == "models" else path.parent
                artifact_path = (base / artifact_path).resolve()
            artifact_uri = str(artifact_path)
            models.append(
                RegisteredModel(
                    model_id=item["model_id"],
                    family=item["family"],
                    version=item["version"],
                    scope=item["scope"],
                    covered_municipalities=frozenset(item["covered_municipalities"]),
                    approved=bool(item["approved"]),
                    artifact_uri=artifact_uri,
                    artifact_sha256=item["artifact_sha256"],
                    interval_log_quantile=float(item["interval"]["absolute_log_residual_quantile"]),
                    interval_nominal_coverage=float(item["interval"]["nominal_coverage"]),
                    interval_observed_coverage=float(item["interval"]["observed_test_coverage"]),
                )
            )
        routes = tuple(
            (item["municipality"], item["province"], item["model_id"])
            for item in raw.get("municipal_routes", [])
        )
        return cls(
            models,
            municipal_routes=routes,
            evaluation_reference_model_id=raw.get("evaluation_reference_model_id"),
        )
