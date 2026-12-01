import { useCallback, useEffect, useRef, useState } from "react";
import type { RawStrokes } from "../ink/handwriting";
import { GenerationError, generateHandwriting } from "../services/api";

export interface GenerationRequest {
  text: string;
  bias: number;
}

export type GenerationState =
  | { status: "idle" }
  | { status: "waiting"; request: GenerationRequest; startedAt: number }
  | { status: "failed"; request: GenerationRequest; message: string };

/**
 * One generation at a time. A new request or `cancel` aborts the one in
 * flight; failures stay until the next request or `dismiss`.
 */
export function useGeneration(onWritten: (request: GenerationRequest, strokes: RawStrokes) => void) {
  const [state, setState] = useState<GenerationState>({ status: "idle" });
  const inFlight = useRef<AbortController | null>(null);
  const written = useRef(onWritten);
  written.current = onWritten;

  const generate = useCallback(async (request: GenerationRequest) => {
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;
    setState({ status: "waiting", request, startedAt: Date.now() });
    try {
      const strokes = await generateHandwriting(request.text, request.bias, controller.signal);
      if (controller.signal.aborted) return;
      setState({ status: "idle" });
      written.current(request, strokes);
    } catch (error) {
      if (controller.signal.aborted) return;
      const message = error instanceof GenerationError ? error.message : "Something went wrong. Try again.";
      setState({ status: "failed", request, message });
    } finally {
      if (inFlight.current === controller) inFlight.current = null;
    }
  }, []);

  const cancel = useCallback(() => {
    inFlight.current?.abort();
    inFlight.current = null;
    setState({ status: "idle" });
  }, []);

  useEffect(() => () => inFlight.current?.abort(), []);

  return { state, generate, cancel, dismiss: cancel };
}

/**
 * True once the wait for `startedAt` has lasted `afterMs`. A warm server
 * answers in about a second, and a waiting state that appears only to vanish
 * reads as a flicker, so the slower signals wait for this.
 */
export function useIsSlow(startedAt: number | null, afterMs: number): boolean {
  const [slowFor, setSlowFor] = useState<number | null>(null);
  useEffect(() => {
    if (startedAt === null) return;
    const timer = setTimeout(() => setSlowFor(startedAt), Math.max(0, startedAt + afterMs - Date.now()));
    return () => clearTimeout(timer);
  }, [startedAt, afterMs]);
  return startedAt !== null && slowFor === startedAt;
}

/** Whole seconds since `startedAt`, ticking until it becomes null. */
export function useElapsedSeconds(startedAt: number | null): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (startedAt === null) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(timer);
  }, [startedAt]);
  return startedAt === null ? 0 : Math.max(0, Math.floor((now - startedAt) / 1000));
}
