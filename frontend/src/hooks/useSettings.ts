import { useCallback, useEffect, useState } from "react";
import type { RGB } from "../ink/ink";
import { readStored, writeStored } from "./storage";

export type PenWidth = "fine" | "medium" | "bold";
export type InkName = "neutral" | "blue-black" | "blue" | "sepia";
export type Background = "transparent" | "paper";
export type Speed = 0.5 | 1 | 2;

export interface Settings {
  /** Sampling bias sent to the model: low is loose and varied, high is neat and regular. */
  neatness: number;
  pen: PenWidth;
  ink: InkName;
  speed: Speed;
  background: Background;
}

export const NEATNESS = { min: 0.5, max: 6, step: 0.1 } as const;

/** Nib diameter as a fraction of the writing's line pitch. */
export const PEN_WIDTHS: Record<PenWidth, { label: string; ratio: number }> = {
  fine: { label: "Fine", ratio: 0.026 },
  medium: { label: "Medium", ratio: 0.034 },
  bold: { label: "Bold", ratio: 0.046 },
};

/** Each ink as it reads on light paper and on dark paper. */
export const INKS: Record<InkName, { label: string; light: RGB; dark: RGB }> = {
  neutral: { label: "Neutral", light: [24, 24, 27], dark: [236, 236, 239] },
  "blue-black": { label: "Blue-black", light: [30, 41, 74], dark: [178, 193, 232] },
  blue: { label: "Blue", light: [30, 64, 175], dark: [140, 170, 255] },
  sepia: { label: "Sepia", light: [92, 58, 30], dark: [216, 180, 142] },
};

/**
 * Milliseconds per pen sample at 1×. Samples are evenly timed, so this
 * replays the writer's own pace (roughly 5 letters a second).
 */
export const NATURAL_MS_PER_POINT = 7;

const DEFAULTS: Settings = { neatness: 2, pen: "medium", ink: "neutral", speed: 1, background: "paper" };
const STORAGE_KEY = "scriptify.settings.v2";

function isSettings(value: unknown): value is Settings {
  const v = value as Settings;
  return (
    !!v &&
    typeof v.neatness === "number" &&
    v.neatness >= NEATNESS.min &&
    v.neatness <= NEATNESS.max &&
    v.pen in PEN_WIDTHS &&
    v.ink in INKS &&
    [0.5, 1, 2].includes(v.speed) &&
    (v.background === "transparent" || v.background === "paper")
  );
}

export function useSettings() {
  const [settings, setSettings] = useState<Settings>(() => readStored(STORAGE_KEY, DEFAULTS, isSettings));
  useEffect(() => writeStored(STORAGE_KEY, settings), [settings]);
  const update = useCallback(<K extends keyof Settings>(key: K, value: Settings[K]) => {
    setSettings((s) => ({ ...s, [key]: value }));
  }, []);
  return { settings, update };
}

/**
 * Fresh ink catches the light for a moment before it settles: a little
 * lighter on light paper, a little brighter on dark.
 */
export function wetInk([r, g, b]: RGB, theme: "light" | "dark"): RGB {
  const amount = theme === "light" ? 0.22 : 0.35;
  const lift = (c: number) => Math.round(c + (255 - c) * amount);
  return [lift(r), lift(g), lift(b)];
}
