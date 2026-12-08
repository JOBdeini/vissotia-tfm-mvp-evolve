from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

TriState = Literal["yes", "no", "unknown"]
PropertyType = Literal["Plurifamiliar", "Unifamiliar", "Finca rústica"]
PropertyCondition = Literal["Malo", "Bueno", "Muy bueno", "Excelente"]


class PublicValuationInput(BaseModel):
    """Contrato básico; los campos avanzados se rechazan mediante ``extra='forbid'``."""

    model_config = ConfigDict(extra="forbid")

    profile: Literal["basic", "detailed"] = "basic"
    address: str | None = Field(default=None, max_length=300)
    municipality: str = Field(min_length=1, max_length=120)
    province: str = Field(min_length=1, max_length=120)
    postal_code: str | None = Field(default=None, pattern=r"^\d{5}$")
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    district: str | None = Field(default=None, max_length=120)
    neighborhood: str | None = Field(default=None, max_length=120)
    floor: int | None = Field(default=None, ge=-5, le=200)
    door: str | None = Field(default=None, max_length=30)
    surface_m2: float = Field(gt=0, le=1_000)
    property_type: PropertyType
    bedrooms: int | None = Field(default=None, ge=0, le=15)
    bathrooms: int | None = Field(default=None, ge=0, le=10)
    is_penthouse: TriState = "unknown"
    condition: PropertyCondition | None = None
    elevator: TriState = "unknown"
    garage: TriState = "unknown"
    storage_room: TriState = "unknown"
    terrace_or_balcony: TriState = "unknown"
    air_conditioning: TriState = "unknown"
    pool: TriState = "unknown"
    green_areas: TriState = "unknown"
    sports_area: TriState = "unknown"
    proposed_price_eur: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def require_detailed_fields(self) -> Self:
        if self.profile == "detailed" and (
            None in (self.postal_code, self.bedrooms, self.bathrooms)
            or "elevator" not in self.model_fields_set
        ):
            raise ValueError(
                "El perfil detallado requiere código postal, dormitorios, baños y ascensor."
            )
        return self

    def model_features(self) -> dict[str, object]:
        """Devuelve exclusivamente las variables autorizadas para inferencia."""

        return self.model_dump(exclude={"profile", "address", "door", "proposed_price_eur"})


class ModelSelection(BaseModel):
    model_id: str
    model_family: str
    version: str
    selection_scope: Literal["municipality", "group", "global", "baseline"]
    selection_reason: str


class ProposedPriceComparison(BaseModel):
    proposed_price_eur: float
    difference_eur: float
    difference_pct: float
    position: Literal["below_interval", "inside_interval", "above_interval", "reference_only"]


class CommercialScenario(BaseModel):
    key: Literal["high_publication", "central_reference", "quick_sale"]
    label: str
    price_eur: float
    adjustment_pct: float
    rule_note: str


class PublicValuationResult(BaseModel):
    valuation_id: str
    central_price_eur: float
    interval_low_eur: float | None
    interval_high_eur: float | None
    model: ModelSelection
    geographic_coverage: str
    data_completeness: float = Field(ge=0, le=1)
    optional_fields_provided: int = Field(ge=0)
    optional_fields_total: int = Field(gt=0)
    warnings: list[str] = Field(default_factory=list)
    human_review_required: bool
    human_review_reasons: list[str] = Field(default_factory=list)
    proposed_price_comparison: ProposedPriceComparison | None = None
    commercial_scenarios: list[CommercialScenario]
    disclaimer: str
