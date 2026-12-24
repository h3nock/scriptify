import { useCallback, useEffect, useState } from "react";
import loose from "../assets/strokes/sample-loose.json";
import natural from "../assets/strokes/sample-natural.json";
import neat from "../assets/strokes/sample-neat.json";
import type { RawStrokes } from "../ink/handwriting";
import { parseHex } from "../ink/color";
import type { RGB } from "../ink/pen";
import { readStored, writeStored } from "./storage";
import type { Theme } from "./useTheme";

export type Neatness = "loose" | "natural" | "neat";
export type PenWidth = "fine" | "medium" | "broad";
export type InkName = "black" | "blue-black" | "blue" | "sepia";
export type Background = "transparent" | "paper";
export type Speed = 0.5 | 1 | 2;

export interface Settings {
  neatness: Neatness;
  pen: PenWidth | "custom";
  /** The visitor's own nib width, as a fraction of the line height. Null until they set one, then remembered. */
  customWidth: number | null;
  ink: InkName | "custom";
  /** The visitor's own ink, as "#rrggbb". Null until they pick one, then remembered. */
  customInk: string | null;
  speed: Speed;
  background: Background;
}

/**
 * How tidily the model writes. `bias` is the sampling bias sent to it, and
 * `sample` is its own "hello" at that bias. Below 0.8 lines often can't be
 * read, and above 2 they stop changing, so three steps cover the useful range.
 */
export const NEATNESS: Record<Neatness, { label: string; bias: number; sample: RawStrokes }> = {
  loose: { label: "Loose", bias: 0.8, sample: loose },
  natural: { label: "Natural", bias: 1.1, sample: natural },
  neat: { label: "Neat", bias: 5, sample: neat },
};

/** Nib width as a fraction of the writing's line height, and as drawn on its button, in px. */
export const PEN_WIDTHS: Record<PenWidth, { label: string; ratio: number; bar: number }> = {
  fine: { label: "Fine", ratio: 0.024, bar: 2 },
  medium: { label: "Medium", ratio: 0.033, bar: 4 },
  broad: { label: "Broad", ratio: 0.047, bar: 6 },
};

/** From a hairline to a marker. */
export const WIDTH_RANGE = { min: 0.008, max: 0.13 } as const;

export function penRatio({ pen, customWidth }: Settings): number {
  return pen === "custom" ? (customWidth ?? PEN_WIDTHS.medium.ratio) : PEN_WIDTHS[pen].ratio;
}

/** Each ink as it reads on light paper and on dark paper. */
export const INKS: Record<InkName, { label: string } & Record<Theme, RGB>> = {
  black: { label: "Black", light: [23, 23, 26], dark: [236, 236, 239] },
  "blue-black": { label: "Blue-black", light: [27, 42, 86], dark: [170, 190, 240] },
  blue: { label: "Blue", light: [24, 66, 196], dark: [128, 164, 255] },
  sepia: { label: "Sepia", light: [104, 60, 28], dark: [224, 184, 140] },
};

/** An ink's name as it looks in the theme: on dark paper, black ink turns white. */
export const inkLabel = (ink: InkName, theme: Theme) =>
  ink === "black" && theme === "dark" ? "White" : INKS[ink].label;

/** The page behind the writing. Keep in sync with --bg in index.css. */
export const PAPER: Record<Theme, RGB> = { light: [255, 255, 255], dark: [13, 14, 17] };

/**
 * Colours for a downloaded file. On paper it matches the page. A transparent
 * one always takes the light-paper ink, so it reads when placed on an ordinary
 * white page even if it was saved from the dark theme.
 */
export function exportColors(settings: Settings, theme: Theme) {
  const { background } = settings;
  const on = background === "paper" ? theme : "light";
  return { ink: inkColor(settings, on), paper: PAPER[on], background: background === "paper" ? PAPER[on] : null };
}

/** The chosen ink. The four presets suit the theme; a custom one stays exactly as picked. */
export function inkColor({ ink, customInk }: Settings, theme: Theme): RGB {
  if (ink !== "custom") return INKS[ink][theme];
  return parseHex(customInk ?? "") ?? INKS.black[theme];
}

export const SPEEDS: Speed[] = [1, 2, 0.5];

const DEFAULTS: Settings = {
  neatness: "natural",
  pen: "medium",
  customWidth: null,
  ink: "blue-black",
  customInk: null,
  speed: 1,
  background: "transparent",
};
const STORAGE_KEY = "scriptify.settings.v3";

function isSettings(value: unknown): value is Settings {
  const v = value as Settings;
  return (
    !!v &&
    v.neatness in NEATNESS &&
    (v.pen === "custom" || v.pen in PEN_WIDTHS) &&
    (v.customWidth === null || (v.customWidth >= WIDTH_RANGE.min && v.customWidth <= WIDTH_RANGE.max)) &&
    (v.ink === "custom" || v.ink in INKS) &&
    (v.customInk === null || (typeof v.customInk === "string" && parseHex(v.customInk) !== null)) &&
    SPEEDS.includes(v.speed) &&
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
