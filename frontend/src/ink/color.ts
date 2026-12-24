import type { RGB } from "./pen";

/** Hue in degrees; saturation and value from 0 to 1. */
export interface HSV {
  h: number;
  s: number;
  v: number;
}

export function hsvToRgb({ h, s, v }: HSV): RGB {
  const channel = (n: number) => {
    const k = (n + h / 60) % 6;
    return Math.round(255 * v * (1 - s * Math.max(0, Math.min(k, 4 - k, 1))));
  };
  return [channel(5), channel(3), channel(1)];
}

export function rgbToHsv([r, g, b]: RGB): HSV {
  const max = Math.max(r, g, b);
  const range = max - Math.min(r, g, b);
  let h = 0;
  if (range > 0) {
    if (max === r) h = ((g - b) / range + 6) % 6;
    else if (max === g) h = (b - r) / range + 2;
    else h = (r - g) / range + 4;
  }
  return { h: h * 60, s: max === 0 ? 0 : range / max, v: max / 255 };
}

export const toHex = (color: RGB) => `#${color.map((c) => c.toString(16).padStart(2, "0")).join("")}`;

/** Reads "#1a2b3c" or "#abc", with or without the "#"; null if it isn't a colour. */
export function parseHex(text: string): RGB | null {
  const digits = text.trim().replace(/^#/, "");
  if (!/^([0-9a-f]{3}|[0-9a-f]{6})$/i.test(digits)) return null;
  const full = digits.length === 3 ? [...digits].map((d) => d + d).join("") : digits;
  return [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16)) as RGB;
}

function luminance(color: RGB): number {
  const [r, g, b] = color.map((c) => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG contrast ratio, from 1 (the same) to 21 (black on white). */
function contrast(a: RGB, b: RGB): number {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (light + 0.05) / (dark + 0.05);
}

/** Whether ink this close to the page's colour would lose its thin strokes. */
export const isFaint = (ink: RGB, paper: RGB) => contrast(ink, paper) < 2;
