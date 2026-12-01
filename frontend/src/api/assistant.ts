export type Profile = "owner" | "professional" | "investor";

export interface AssistantReply {
  answer: string;
  sources: Array<{ title: string; section?: string; url?: string }>;
  mode: "corpus" | "gemini";
  follow_up_questions?: string[];
}

export async function sendQuestion(
  question: string,
  profile: Profile,
  previousQuestion?: string,
): Promise<AssistantReply> {
  const baseUrl =
    import.meta.env.VITE_API_BASE_URL || (import.meta.env.DEV ? "http://localhost:8000" : "");
  const response = await fetch(`${baseUrl}/api/v1/assistant/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, profile, previous_question: previousQuestion }),
    signal: AbortSignal.timeout(45000),
  });
  if (!response.ok) throw new Error("No se pudo responder. Vuelve a intentarlo en unos instantes.");
  return response.json() as Promise<AssistantReply>;
}
