import { useEffect, useRef, useState } from "react";

import vissotiaLogo from "../assets/vissotia-logo.png";

const site = "https://vissotia.es";
const preferenceKey = "vissotia-evolve:cookie-notice:v1";
const legalLinks = [
  ["Aviso legal", "/legal/aviso-legal"],
  ["Privacidad", "/legal/privacidad"],
  ["Cookies", "/legal/cookies"],
  ["Términos", "/legal/terminos"],
] as const;

function hasRememberedPreference() {
  try {
    return window.localStorage.getItem(preferenceKey) === "accepted";
  } catch {
    return false;
  }
}

export default function SiteFooter() {
  const [noticeOpen, setNoticeOpen] = useState(() => !hasRememberedPreference());
  const settingsButton = useRef<HTMLButtonElement>(null);
  const noticeTitle = useRef<HTMLHeadingElement>(null);
  const openedFromFooter = useRef(false);

  useEffect(() => {
    if (noticeOpen && openedFromFooter.current) noticeTitle.current?.focus();
  }, [noticeOpen]);

  function showPreferences() {
    openedFromFooter.current = true;
    if (noticeOpen) noticeTitle.current?.focus();
    else setNoticeOpen(true);
  }

  function closeNotice(remember: boolean) {
    try {
      if (remember) window.localStorage.setItem(preferenceKey, "accepted");
      else window.localStorage.removeItem(preferenceKey);
    } catch {
      // The visitor can still dismiss the notice if storage is unavailable.
    }

    setNoticeOpen(false);
    if (openedFromFooter.current) settingsButton.current?.focus({ preventScroll: true });
    openedFromFooter.current = false;
  }

  return (
    <>
      <footer className="site-footer">
        <div className="site-footer-top">
          <div className="site-footer-brand">
            <img src={vissotiaLogo} alt="VISSOTIA · Single Source of Truth" width="1250" height="1250" />
            <p>IA contextual y SSoT para operaciones inmobiliarias.</p>
          </div>
          <a className="site-footer-website" href={site}>
            Visitar vissotia.es <span aria-hidden="true">↗</span>
          </a>
        </div>

        <div className="site-footer-bottom">
          <nav className="site-footer-legal" aria-label="Información legal de VISSOTIA">
            {legalLinks.map(([label, path]) => (
              <a key={path} href={site + path}>{label}</a>
            ))}
            <button
              type="button"
              ref={settingsButton}
              onClick={showPreferences}
              aria-expanded={noticeOpen}
            >
              Configuración de cookies
            </button>
          </nav>
          <small>© {new Date().getFullYear()} VISSOTIA</small>
        </div>
      </footer>

      {noticeOpen && (
        <aside className="cookie-notice" aria-labelledby="cookie-notice-title">
          <h2 id="cookie-notice-title" tabIndex={-1} ref={noticeTitle}>
            Preferencias de cookies
          </h2>
          <p>
            Esta demo no usa cookies de analítica ni publicidad. Si lo eliges, guardamos esta
            preferencia en tu navegador. Puedes cambiarla en cualquier momento desde el pie de página.
          </p>
          <a href={site + "/legal/cookies"}>Política de cookies de VISSOTIA</a>
          <div className="cookie-notice-actions">
            <button className="secondary-action" type="button" onClick={() => closeNotice(false)}>
              Continuar sin guardar
            </button>
            <button className="primary-action" type="button" onClick={() => closeNotice(true)}>
              Recordar mi elección
            </button>
          </div>
        </aside>
      )}
    </>
  );
}
