import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import Markdown from "react-markdown";

import { sendQuestion } from "../../api/assistant";
import type { AssistantReply, Profile } from "../../api/assistant";

const prompts = [
  "¿Qué es VISSOTIA?",
  "¿Cómo puede ayudarme a vender una vivienda?",
  "¿Qué significa Single Source of Truth?",
];

interface Turn extends AssistantReply {
  question: string;
}

export default function AssistantPanel() {
  const [profile, setProfile] = useState<Profile>("owner");
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const questionRef = useRef<HTMLInputElement>(null);
  const returnToQuestion = useRef(false);

  useEffect(() => {
    if (!pending && returnToQuestion.current) {
      questionRef.current?.focus();
      returnToQuestion.current = false;
    }
  }, [pending]);

  async function ask(input: string) {
    const cleanQuestion = input.trim();
    if (!cleanQuestion || pending) return;
    setPending(true);
    setError("");
    setQuestion(cleanQuestion);
    try {
      const reply = await sendQuestion(cleanQuestion, profile, turns.at(-1)?.question);
      setTurns((current) => [...current, { question: cleanQuestion, ...reply }]);
      setQuestion("");
    } catch {
      setError("No se pudo responder. Vuelve a intentarlo en unos instantes.");
    } finally {
      returnToQuestion.current = true;
      setPending(false);
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void ask(question);
  }

  function reset() {
    setTurns([]);
    setError("");
    setQuestion("");
  }

  return (
    <section className="panel assistant-panel" aria-labelledby="assistant-title">
      <h2 id="assistant-title">Asistente Qué es VISSOTIA</h2>
      <p>Pregunta sobre VISSOTIA y cómo puede ayudarte a preparar la venta de una vivienda.</p>
      <div className="assistant-toolbar">
        <label className="form-field">
          <span>Tu perfil</span>
          <select disabled={pending} value={profile} onChange={(event) => {
            setProfile(event.target.value as Profile);
            reset();
          }}>
            <option value="owner">Propietario particular</option>
            <option value="professional">Profesional inmobiliario</option>
            <option value="investor">Inversor</option>
          </select>
        </label>
        {!!turns.length && (
          <button className="secondary-action" type="button" disabled={pending} onClick={() => {
            reset();
            questionRef.current?.focus();
          }}>
            Nueva conversación
          </button>
        )}
      </div>
      {!turns.length && (
        <div className="assistant-prompts" aria-label="Preguntas sugeridas">
          {prompts.map((prompt) => (
            <button className="secondary-action" type="button" key={prompt}
              disabled={pending} onClick={() => void ask(prompt)}>
              {prompt}
            </button>
          ))}
        </div>
      )}
      <div role="log" aria-label="Conversación" className="assistant-thread">
        {turns.map((turn, index) => (
          <div className="assistant-turn" key={index}>
            <div className="assistant-question"><strong>Tú</strong><p>{turn.question}</p></div>
            <div className="assistant-answer">
              <strong>{turn.mode === "corpus" ? "Corpus público de VISSOTIA" : "Asistente VISSOTIA"}</strong>
              <Markdown
                skipHtml
                allowedElements={["p", "strong", "em", "ol", "ul", "li", "blockquote", "code", "br"]}
                unwrapDisallowed
              >
                {turn.answer}
              </Markdown>
              {turn.sources.length > 0 && (
                <details>
                  <summary>Fuentes consultadas</summary>
                  <ul>
                    {turn.sources.map((source, sourceIndex) => {
                      const label = [source.title, source.section].filter(Boolean).join(" · ");
                      return (
                        <li key={sourceIndex}>
                          {source.url?.startsWith("https://") ? (
                            <a href={source.url} target="_blank" rel="noreferrer">{label}</a>
                          ) : label}
                        </li>
                      );
                    })}
                  </ul>
                </details>
              )}
              {index === turns.length - 1 && !!turn.follow_up_questions?.length && (
                <div className="assistant-follow-ups" role="group" aria-labelledby="follow-up-label">
                  <strong id="follow-up-label">¿Quieres saber…?</strong>
                  <div className="assistant-prompts">
                    {turn.follow_up_questions.map((prompt) => (
                      <button className="secondary-action" type="button" key={prompt}
                        disabled={pending} onClick={() => void ask(prompt)}>
                        {prompt}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
      <div role="status">{pending ? <p>Buscando en las fuentes públicas…</p> : null}</div>
      {error && <p className="form-error" role="alert">{error}</p>}
      <form className="assistant-composer" onSubmit={submit}>
        <label className="form-field">
          <span>Tu pregunta</span>
          <input ref={questionRef} value={question} maxLength={1000} readOnly={pending} required
            aria-describedby="assistant-privacy"
            onChange={(event) => setQuestion(event.target.value)} />
        </label>
        <button className="primary-action" disabled={pending || !question.trim()} type="submit">
          Enviar
        </button>
      </form>
      <small id="assistant-privacy">
        Usa preguntas generales y evita direcciones, datos de contacto y documentación.
      </small>
    </section>
  );
}
