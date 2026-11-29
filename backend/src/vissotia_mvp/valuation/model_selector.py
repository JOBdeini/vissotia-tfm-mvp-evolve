import unicodedata

from vissotia_mvp.valuation.model_registry import ModelRegistry, RegisteredModel


class NoValidatedModelError(LookupError):
    """No existe un modelo aprobado para el ámbito solicitado."""


def normalize_place(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.strip().casefold())
    return "".join(character for character in normalized if not unicodedata.combining(character))


class GeographicModelSelector:
    """Selecciona modelos aprobados sin aplicar correcciones territoriales posteriores."""

    _SCOPE_ORDER = {"municipality": 0, "group": 1, "global": 2, "baseline": 3}

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        approved = {model.model_id: model for model in registry.approved_models()}
        self._routes = {}
        for municipality, province, model_id in registry.municipal_routes:
            key = (normalize_place(municipality), normalize_place(province))
            model = approved.get(model_id)
            if key in self._routes or not all(key):
                raise ValueError(
                    f"Ruta municipal inválida o duplicada: {municipality}, {province}."
                )
            if model is None or not self._covers(model, key[0]):
                raise ValueError(
                    f"Modelo sin aprobación o cobertura para {municipality}: {model_id}."
                )
            self._routes[key] = model

    @staticmethod
    def _covers(model: RegisteredModel, municipality: str) -> bool:
        return not model.covered_municipalities or municipality in {
            normalize_place(item) for item in model.covered_municipalities
        }

    def select(self, municipality: str, province: str | None = None) -> RegisteredModel:
        requested = normalize_place(municipality)
        if province is not None:
            routed = self._routes.get((requested, normalize_place(province)))
            if routed is not None:
                return routed
        candidates = [
            model for model in self.registry.approved_models() if self._covers(model, requested)
        ]
        if not candidates:
            raise NoValidatedModelError(
                f"No existe un modelo validado para el municipio: {municipality}."
            )
        return min(candidates, key=lambda model: self._SCOPE_ORDER[model.scope])
