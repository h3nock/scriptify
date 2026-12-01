import type { RawStrokes } from "../ink/handwriting";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "https://h3nock-scriptify-api.hf.space"
).replace(/\/+$/, "");

/** The demo runs on one shared CPU; give a cold start plenty of room. */
const REQUEST_TIMEOUT_MS = 180_000;

/** A failed generation, with a message written for the person waiting on it. */
export class GenerationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "GenerationError";
  }
}

function messageForStatus(status: number): string {
  if (status === 422) return "The server couldn’t read that line. Try different wording.";
  if (status === 503) return "The writing server is starting up or busy. Try again in a minute.";
  if (status >= 500) return "The writing server hit an error. Try again in a moment.";
  return "The writing server turned the request down. Try again in a moment.";
}

/**
 * Asks the model to write `text`. Rejects with a GenerationError on failure,
 * or with an AbortError if `signal` is aborted by the caller.
 */
export async function generateHandwriting(
  text: string,
  bias: number,
  signal: AbortSignal,
): Promise<RawStrokes> {
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(), REQUEST_TIMEOUT_MS);
  const abort = () => timeout.abort();
  signal.addEventListener("abort", abort);

  try {
    const response = await fetch(`${API_BASE_URL}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ text, bias }),
      signal: timeout.signal,
    });
    if (!response.ok) throw new GenerationError(messageForStatus(response.status));

    const data: { strokes?: RawStrokes } = await response.json();
    if (!Array.isArray(data.strokes) || data.strokes.length === 0) {
      throw new GenerationError("The pen came back without any strokes. Try again.");
    }
    return data.strokes;
  } catch (error) {
    if (error instanceof GenerationError) throw error;
    if (signal.aborted) throw error;
    if (timeout.signal.aborted) {
      throw new GenerationError("The writing server didn’t answer within 3 minutes. Try again in a moment.");
    }
    throw new GenerationError("Couldn’t reach the writing server. Check your connection, then try again.");
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", abort);
  }
}

/**
 * Reports whether the server answers its health check. Called on load, which
 * also wakes a sleeping server while the visitor is still typing.
 */
export async function checkServerHealth(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE_URL}/health`, { headers: { Accept: "application/json" } });
    return response.ok;
  } catch {
    return false;
  }
}
