import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import {
  createValuation,
  TriState,
  ValuationPayload,
  ValuationResult,
} from "../../api/valuation";

const TRI_STATE_OPTIONS: Array<{ value: TriState; label: string }> = [
  { value: "unknown", label: "No informado" },
  { value: "yes", label: "Sí" },
  { value: "no", label: "No" },
];

const BINARY_FIELDS = [
  { key: "is_penthouse", label: "¿Es ático?" },
  { key: "elevator", label: "Ascensor" },
  { key: "garage", label: "Garaje o cochera" },
  { key: "storage_room", label: "Trastero" },
  { key: "terrace_or_balcony", label: "Terraza o balcón" },
  { key: "air_conditioning", label: "Aire acondicionado" },
  { key: "pool", label: "Piscina" },
  { key: "green_areas", label: "Zonas verdes" },
  { key: "sports_area", label: "Zona deportiva" },
] as const;

type ValuationDraft = Omit<ValuationPayload, "surface_m2" | "property_type" | "elevator"> & {
  elevator?: TriState;
  surface_m2?: number;
  property_type?: ValuationPayload["property_type"];
};

const INITIAL_FORM: ValuationDraft = {
  profile: "basic",
  municipality: "",
  province: "",
  is_penthouse: "unknown",
  garage: "unknown",
  storage_room: "unknown",
  terrace_or_balcony: "unknown",
  air_conditioning: "unknown",
  pool: "unknown",
  green_areas: "unknown",
  sports_area: "unknown",
};

const VALIDATION_MESSAGES: Record<string, string> = {
  municipality: "Selecciona un municipio.",
  postal_code: "Introduce un código postal de cinco cifras o deja el campo vacío.",
  surface_m2: "Introduce una superficie entre 15 y 1.000 m².",
  property_type: "Selecciona la tipología de la vivienda.",
  latitude: "Introduce una latitud entre −90 y 90.",
  longitude: "Introduce una longitud entre −180 y 180.",
  elevator: "Selecciona Sí, No o No informado para el ascensor.",
  floor: "Introduce una planta con un número entero entre −5 y 200.",
  bedrooms: "Introduce un número entero de dormitorios entre 0 y 15.",
  bathrooms: "Introduce un número entero de baños entre 0 y 10.",
  proposed_price_eur: "Introduce un precio propuesto de al menos 0,01 €.",
};

function optionalNumber(value: string): number | undefined {
  return value === "" ? undefined : Number(value);
}

function optionalText(value: string): string | undefined {
  const normalized = value.trim();
  return normalized || undefined;
}

function formatEur(value: number): string {
  return new Intl.NumberFormat("es-ES", {
    style: "currency",
    currency: "EUR",
    maximumFractionDigits: 0,
  }).format(value);
}

function comparisonLabel(position: string): string {
  if (position === "below_interval") return "por debajo del intervalo";
  if (position === "above_interval") return "por encima del intervalo";
  return "dentro del intervalo";
}

export default function ValuationPanel() {
  const [form, setForm] = useState<ValuationDraft>(INITIAL_FORM);
  const [result, setResult] = useState<ValuationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [invalidField, setInvalidField] = useState<
    { control: HTMLInputElement | HTMLSelectElement; message: string } | null
  >(null);
  const [loading, setLoading] = useState(false);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  const focusFormOnReset = useRef(false);
  const detailed = form.profile === "detailed";
  const requiredMark = <span aria-hidden="true"> *</span>;

  useEffect(() => {
    invalidField?.control.focus();
  }, [invalidField]);

  useEffect(() => {
    if (error) errorRef.current?.focus();
  }, [error]);

  useEffect(() => {
    if (focusFormOnReset.current && !result) {
      headingRef.current?.focus();
      focusFormOnReset.current = false;
    }
  }, [result]);

  function setField<K extends keyof ValuationDraft>(key: K, value: ValuationDraft[K]) {
    if (invalidField?.control.name === key) setInvalidField(null);
    setForm((current) => ({ ...current, [key]: value }));
  }

  function setMunicipality(value: string) {
    if (invalidField?.control.name === "municipality") setInvalidField(null);
    setForm((current) => ({ ...current, municipality: value, province: value }));
  }

  function validationProps(name: string, hint?: string) {
    const invalid = invalidField?.control.name === name;
    return {
      name,
      "aria-labelledby": `${name}-label`,
      "aria-invalid": invalid || undefined,
      "aria-describedby": [hint, invalid ? `${name}-error` : undefined].filter(Boolean).join(" ")
        || undefined,
    };
  }

  function fieldError(name: string) {
    return invalidField?.control.name === name
      ? <span id={`${name}-error`} className="field-error" role="alert">{invalidField.message}</span>
      : null;
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (loading) return;
    const invalid = event.currentTarget.querySelector<HTMLInputElement | HTMLSelectElement>(
      "input:invalid, select:invalid",
    );
    setError(null);
    if (invalid) {
      setInvalidField({
        control: invalid,
        message: invalid.name === "postal_code" && detailed
          ? "Introduce un código postal de cinco cifras."
          : VALIDATION_MESSAGES[invalid.name] ?? "Revisa el valor de este campo.",
      });
      return;
    }
    const { surface_m2, property_type } = form;
    if (surface_m2 === undefined || !property_type) return;
    setInvalidField(null);
    setLoading(true);
    try {
      setResult(await createValuation({
        ...form, surface_m2, property_type, elevator: form.elevator ?? "unknown",
      }));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "No se pudo calcular la valoración.");
    } finally {
      setLoading(false);
    }
  }

  if (result) {
    return <ValuationResultView result={result} onReset={() => {
      focusFormOnReset.current = true;
      setForm(INITIAL_FORM);
      setResult(null);
    }} />;
  }

  return (
    <section className="panel valuation-panel" aria-labelledby="valuation-title">
      <p className="eyebrow">Valorador público</p>
      <h2 id="valuation-title" ref={headingRef} tabIndex={-1}>Obtén una referencia orientativa</h2>
      <p>
        Estima un precio inicial de publicación a partir de los datos de la vivienda.
        La consulta es anónima y la dirección se introduce manualmente.
      </p>

      <form className="valuation-form" noValidate onSubmit={submit}>
        <label className="form-field">
          <span id="valuation-profile-label">Perfil de valoración</span>
          <select aria-labelledby="valuation-profile-label" aria-describedby="valuation-profile-hint" value={form.profile} onChange={(event) => {
            setInvalidField(null);
            setField("profile", event.target.value === "detailed" ? "detailed" : "basic");
          }}>
            <option value="basic">Básico</option>
            <option value="detailed">Detallado</option>
          </select>
          <small id="valuation-profile-hint">
            El básico pide municipio, superficie y tipología. El detallado también pide
            código postal, dormitorios, baños y una respuesta sobre el ascensor.
          </small>
        </label>
        <fieldset>
          <legend>Ubicación</legend>
          <div className="form-grid form-grid--two">
            <label className="form-field form-field--wide">
              <span>Dirección exacta <small>(no participa en el modelo)</small></span>
              <input
                value={form.address || ""}
                onChange={(event) => setField("address", optionalText(event.target.value))}
                placeholder="Calle, número"
              />
            </label>
            <label className="form-field">
              <span id="municipality-label">Municipio{requiredMark}</span>
              <select {...validationProps("municipality")} required value={form.municipality} onChange={(event) => setMunicipality(event.target.value)}>
                <option value="">Selecciona un municipio</option>
                <option>Madrid</option>
                <option>Sevilla</option>
                <option>Córdoba</option>
              </select>
              {fieldError("municipality")}
            </label>
            <label className="form-field">
              <span id="postal_code-label">Código postal{detailed && requiredMark}</span>
              <input
                {...validationProps("postal_code", "postal-code-hint")}
                required={detailed}
                inputMode="numeric"
                pattern="[0-9]{5}"
                value={form.postal_code || ""}
                onChange={(event) => setField("postal_code", optionalText(event.target.value))}
                placeholder="28001"
              />
              <small id="postal-code-hint">Cinco cifras, por ejemplo 28001.</small>
              {fieldError("postal_code")}
            </label>
            <label className="form-field">
              <span>Distrito</span>
              <input value={form.district || ""} onChange={(event) => setField("district", optionalText(event.target.value))} />
            </label>
            <label className="form-field">
              <span>Barrio</span>
              <input value={form.neighborhood || ""} onChange={(event) => setField("neighborhood", optionalText(event.target.value))} />
            </label>
            <label className="form-field">
              <span id="latitude-label">Latitud</span>
              <input {...validationProps("latitude")} type="number" min="-90" max="90" step="any" value={form.latitude ?? ""} onChange={(event) => setField("latitude", optionalNumber(event.target.value))} />
              {fieldError("latitude")}
            </label>
            <label className="form-field">
              <span id="longitude-label">Longitud</span>
              <input {...validationProps("longitude")} type="number" min="-180" max="180" step="any" value={form.longitude ?? ""} onChange={(event) => setField("longitude", optionalNumber(event.target.value))} />
              {fieldError("longitude")}
            </label>
            <label className="form-field">
              <span id="floor-label">Planta</span>
              <input {...validationProps("floor")} type="number" min="-5" max="200" value={form.floor ?? ""} onChange={(event) => setField("floor", optionalNumber(event.target.value))} />
              {fieldError("floor")}
            </label>
            <label className="form-field">
              <span>Puerta <small>(no participa en el modelo)</small></span>
              <input value={form.door || ""} onChange={(event) => setField("door", optionalText(event.target.value))} />
            </label>
          </div>
        </fieldset>

        <fieldset>
          <legend>Características</legend>
          <div className="form-grid form-grid--three">
            <label className="form-field">
              <span id="surface_m2-label">Superficie (m²){requiredMark}</span>
              <input {...validationProps("surface_m2", "surface-hint")} required min="15" max="1000" step="any" type="number" value={form.surface_m2 ?? ""} onChange={(event) => setField("surface_m2", optionalNumber(event.target.value))} />
              <small id="surface-hint">Entre 15 y 1.000 m².</small>
              {fieldError("surface_m2")}
            </label>
            <label className="form-field">
              <span id="property_type-label">Tipología{requiredMark}</span>
              <select {...validationProps("property_type")} required value={form.property_type ?? ""} onChange={(event) => setField("property_type", optionalText(event.target.value) as ValuationDraft["property_type"])}>
                <option value="">Selecciona una tipología</option>
                <option>Plurifamiliar</option>
                <option>Unifamiliar</option>
                <option>Finca rústica</option>
              </select>
              {fieldError("property_type")}
            </label>
            <label className="form-field">
              <span>Conservación</span>
              <select value={form.condition || ""} onChange={(event) => setField("condition", optionalText(event.target.value) as ValuationPayload["condition"])}>
                <option value="">No informado</option>
                <option>Malo</option>
                <option>Bueno</option>
                <option>Muy bueno</option>
                <option>Excelente</option>
              </select>
            </label>
            <label className="form-field">
              <span id="bedrooms-label">Dormitorios{detailed && requiredMark}</span>
              <input {...validationProps("bedrooms")} required={detailed} min="0" max="15" type="number" value={form.bedrooms ?? ""} onChange={(event) => setField("bedrooms", optionalNumber(event.target.value))} />
              {fieldError("bedrooms")}
            </label>
            <label className="form-field">
              <span id="bathrooms-label">Baños{detailed && requiredMark}</span>
              <input {...validationProps("bathrooms")} required={detailed} min="0" max="10" type="number" value={form.bathrooms ?? ""} onChange={(event) => setField("bathrooms", optionalNumber(event.target.value))} />
              {fieldError("bathrooms")}
            </label>
            {BINARY_FIELDS.map(({ key, label }) => {
              const required = key === "elevator" && detailed;
              return (
                <label className="form-field" key={key}>
                  <span id={`${key}-label`}>{label}{required && requiredMark}</span>
                  <select
                    {...validationProps(key)}
                    required={required}
                    value={form[key] ?? (required ? "" : "unknown")}
                    onChange={(event) => setField(key, optionalText(event.target.value) as TriState | undefined)}
                  >
                    {required && <option value="">Selecciona una opción</option>}
                    {TRI_STATE_OPTIONS.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
                  </select>
                  {fieldError(key)}
                </label>
              );
            })}
          </div>
        </fieldset>

        <fieldset>
          <legend>Comparación opcional</legend>
          <label className="form-field">
            <span id="proposed_price_eur-label">Precio propuesto (€) <small>(no participa en el modelo)</small></span>
            <input {...validationProps("proposed_price_eur")} min="0.01" step="0.01" type="number" value={form.proposed_price_eur ?? ""} onChange={(event) => setField("proposed_price_eur", optionalNumber(event.target.value))} />
            {fieldError("proposed_price_eur")}
          </label>
        </fieldset>

        <small>* Campos obligatorios</small>
        {error && <div className="form-error" role="alert" ref={errorRef} tabIndex={-1}>{error}</div>}
        <div role="status" className="visually-hidden">
          {loading ? "Calculando valoración…" : ""}
        </div>
        <button className="primary-action" aria-disabled={loading} type="submit">
          {loading ? "Calculando…" : "Calcular valoración orientativa"}
        </button>
      </form>
    </section>
  );
}

function ValuationResultView({ result, onReset }: { result: ValuationResult; onReset: () => void }) {
  const comparison = result.proposed_price_comparison;
  const modelName = result.model.model_family === "catboost" ? "CatBoost"
    : result.model.model_family === "xgboost" ? "XGBoost"
    : result.model.model_family;
  const { interval_low_eur: low, interval_high_eur: high } = result;
  const hasInterval = low !== null && high !== null;
  const hasScenarios = result.commercial_scenarios.length > 0;
  const resultHeadingRef = useRef<HTMLHeadingElement>(null);
  useEffect(() => resultHeadingRef.current?.focus(), []);
  return (
    <section className="panel result-panel" aria-labelledby="result-title">
      <p className="eyebrow">Resultado orientativo</p>
      <h2 id="result-title" ref={resultHeadingRef} tabIndex={-1} aria-describedby="result-interval">
        <span className="visually-hidden">Resultado orientativo: </span>{formatEur(result.central_price_eur)}
      </h2>
      <p className="result-interval" id="result-interval">
        {hasInterval
          ? <>Intervalo de incertidumbre: <strong>{formatEur(low)}</strong> — <strong>{formatEur(high)}</strong></>
          : "Referencia de precio anunciado. Aún no hay una horquilla validada para esta estimación."}
      </p>
      <p>
        Usa esta cifra como punto de partida para decidir qué precio anunciar.
        El precio final de venta dependerá del inmueble, del mercado y de la negociación.
      </p>
      <details className="valuation-explanation">
        <summary>Cómo se calcula esta estimación</summary>
        <dl>
          <dt>Modelo utilizado</dt>
          <dd>{modelName} · versión {result.model.version}</dd>
          <dt>Estimación central</dt>
          <dd>
            El modelo aprende de precios anunciados y tiene en cuenta el municipio, la
            tipología, la superficie y las características adicionales que hayas informado.
          </dd>
          {hasInterval && <>
            <dt>Intervalo de incertidumbre</dt>
            <dd>
              Refleja los errores observados al probar el modelo con anuncios posteriores.
              Sus límites no son precios mínimo y máximo de venta.
            </dd>
          </>}
          {hasScenarios && <>
            <dt>Escenarios comerciales</dt>
            <dd>
              Se calculan aplicando porcentajes a la estimación central. Sirven para comparar
              estrategias de publicación. El escenario rápido no predice el plazo de venta.
            </dd>
          </>}
        </dl>
      </details>

      <div className="result-grid">
        <article className="result-card"><span>Cobertura</span><strong>Mercado local</strong><p>{result.geographic_coverage}</p></article>
        <article className="result-card">
          <span>Datos opcionales informados</span>
          <strong>{result.optional_fields_provided} de {result.optional_fields_total}</strong>
          <p>{result.warnings.length ? `${result.warnings.length} advertencias` : "Sin advertencias"}</p>
        </article>
      </div>

      {comparison && (
        <div className="comparison-box">
          <strong>Precio propuesto: {formatEur(comparison.proposed_price_eur)}</strong>
          <span>{comparison.position !== "reference_only" && `${comparisonLabel(comparison.position)} · `}{comparison.difference_pct > 0 ? "+" : ""}{comparison.difference_pct.toLocaleString("es-ES")} % frente a la referencia central</span>
        </div>
      )}

      {(result.warnings.length > 0 || result.human_review_required) && (
        <div className={result.human_review_required ? "review-box review-box--required" : "review-box"}>
          <strong>{result.human_review_required ? "Se recomienda revisión humana" : "Advertencias de los datos"}</strong>
          <ul>{[...result.human_review_reasons, ...result.warnings].map((warning) => <li key={warning}>{warning}</li>)}</ul>
        </div>
      )}

      {hasScenarios && <>
        <h3>Escenarios comerciales</h3>
        <p>Los porcentajes de cada escenario son reglas comerciales configurables aplicadas a la estimación central.</p>
        <div className="scenario-grid">
          {result.commercial_scenarios.map((scenario) => (
            <article className="scenario-card" key={scenario.key}>
              <span>{scenario.label}</span><strong>{formatEur(scenario.price_eur)}</strong>
              <small>{scenario.adjustment_pct > 0 ? "+" : ""}{scenario.adjustment_pct} %</small>
            </article>
          ))}
        </div>
      </>}

      <p className="disclaimer">{result.disclaimer}</p>
      <section className="valuation-next-step" aria-labelledby="professional-review-title">
        <h3 id="professional-review-title">Contrasta el resultado con un profesional</h3>
        <p>
          Lleva esta referencia a un profesional inmobiliario para que revise el inmueble y
          los comparables de la zona. Si quieres usar VISSOTIA en ese proceso, solicita una demo
          para conocer la herramienta y consultar las opciones de contratación.
        </p>
        <div className="valuation-result-actions">
          <a className="primary-action" href="https://vissotia.es/solicitar-demo">
            Solicitar una demo de VISSOTIA
          </a>
          <button className="secondary-action" onClick={onReset} type="button">
            Realizar otra valoración
          </button>
        </div>
      </section>
    </section>
  );
}
