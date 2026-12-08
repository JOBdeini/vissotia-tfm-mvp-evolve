export type TriState = "yes" | "no" | "unknown";

export interface ValuationPayload {
  profile?: "basic" | "detailed";
  address?: string;
  municipality: string;
  province: string;
  postal_code?: string;
  latitude?: number;
  longitude?: number;
  district?: string;
  neighborhood?: string;
  floor?: number;
  door?: string;
  surface_m2: number;
  property_type: "Plurifamiliar" | "Unifamiliar" | "Finca rústica";
  bedrooms?: number;
  bathrooms?: number;
  is_penthouse: TriState;
  condition?: "Malo" | "Bueno" | "Muy bueno" | "Excelente";
  elevator: TriState;
  garage: TriState;
  storage_room: TriState;
  terrace_or_balcony: TriState;
  air_conditioning: TriState;
  pool: TriState;
  green_areas: TriState;
  sports_area: TriState;
  proposed_price_eur?: number;
}

export interface ValuationResult {
  valuation_id: string;
  central_price_eur: number;
  interval_low_eur: number | null;
  interval_high_eur: number | null;
  model: {
    model_id: string;
    model_family: string;
    version: string;
    selection_scope: string;
    selection_reason: string;
  };
  geographic_coverage: string;
  data_completeness: number;
  optional_fields_provided: number;
  optional_fields_total: number;
  warnings: string[];
  human_review_required: boolean;
  human_review_reasons: string[];
  proposed_price_comparison: null | {
    proposed_price_eur: number;
    difference_eur: number;
    difference_pct: number;
    position: "below_interval" | "inside_interval" | "above_interval" | "reference_only";
  };
  commercial_scenarios: Array<{
    key: string;
    label: string;
    price_eur: number;
    adjustment_pct: number;
    rule_note: string;
  }>;
  disclaimer: string;
}

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || (import.meta.env.DEV ? "http://localhost:8000" : "");

export async function createValuation(payload: ValuationPayload): Promise<ValuationResult> {
  const response = await fetch(`${API_BASE_URL}/api/v1/valuations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).catch(() => {
    throw new Error("No se pudo conectar con el valorador. Inténtalo de nuevo en unos instantes.");
  });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const message = response.status >= 500
      ? "El valorador no está disponible en este momento. Inténtalo más tarde."
      : body?.detail?.message || body?.detail || "No se pudo calcular la valoración.";
    throw new Error(typeof message === "string" ? message : "Solicitud de valoración no válida.");
  }
  if (!body) throw new Error("No se recibió el resultado de la valoración. Inténtalo de nuevo.");
  return body as ValuationResult;
}
