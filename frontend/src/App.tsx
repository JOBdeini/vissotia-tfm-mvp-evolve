import { useState } from "react";

import vissotiaLogo from "./assets/vissotia-logo.png";
import SiteFooter from "./components/SiteFooter";
import AssistantPanel from "./features/assistant/AssistantPanel";
import ValuationPanel from "./features/valuation/ValuationPanel";

type ActiveView = "valuation" | "assistant";

export default function App() {
  const [activeView, setActiveView] = useState<ActiveView>("valuation");

  return (
    <div className="app-shell">
      <header className="hero">
        <div className="hero-brand">
          <img src={vissotiaLogo} alt="VISSOTIA · Single Source of Truth" width="1250" height="1250" />
          <span>TFM Evolve</span>
        </div>
        <h1>Valorador inmobiliario y asistente</h1>
      </header>

      <nav className="view-switcher" aria-label="Herramientas del MVP">
        <button
          className={activeView === "valuation" ? "active" : ""}
          aria-pressed={activeView === "valuation"}
          onClick={() => setActiveView("valuation")}
          type="button"
        >
          Valorar una vivienda
        </button>
        <button
          className={activeView === "assistant" ? "active" : ""}
          aria-pressed={activeView === "assistant"}
          onClick={() => setActiveView("assistant")}
          type="button"
        >
          Preguntar al asistente
        </button>
      </nav>

      <main>
        {activeView === "valuation" ? <ValuationPanel /> : <AssistantPanel />}
      </main>
      <SiteFooter />
    </div>
  );
}
