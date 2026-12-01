/**
 * Ink framing and export. The artboard on screen and every export share
 * `inkBounds`, so a download is exactly what the artboard shows.
 */
import type { HandwritingLayout } from "./handwriting";
import { strokePath, type RGB } from "./ink";

const PNG_SCALE = 3;

export interface Bounds {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** The writing's extent plus a margin proportional to the nib, in layout pixels. */
export function inkBounds(layout: HandwritingLayout, nib: number): Bounds {
  const pad = nib * 4;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const { points } of layout.strokes) {
    for (const { x, y } of points) {
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
  }
  return { x: minX - pad, y: minY - pad, width: maxX - minX + pad * 2, height: maxY - minY + pad * 2 };
}

/** Pixel size of a PNG export of this layout. */
export function pngSize(bounds: Bounds): { width: number; height: number } {
  return { width: Math.ceil(bounds.width * PNG_SCALE), height: Math.ceil(bounds.height * PNG_SCALE) };
}

const css = (c: RGB) => `rgb(${c.join(",")})`;

/** `background` is a CSS colour, or null for a transparent export. */
export function handwritingSvg(layout: HandwritingLayout, nib: number, ink: RGB, background: string | null): string {
  const b = inkBounds(layout, nib);
  const d = layout.strokes.map((s) => strokePath(s, nib)).join("");
  const w = Math.ceil(b.width);
  const h = Math.ceil(b.height);
  const x = b.x.toFixed(2);
  const y = b.y.toFixed(2);
  const fill = background ? `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${background}"/>` : "";
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="${x} ${y} ${w} ${h}">` +
    `${fill}<path fill="${css(ink)}" d="${d}"/></svg>`
  );
}

export function handwritingPng(layout: HandwritingLayout, nib: number, ink: RGB, background: string | null): Promise<Blob> {
  const b = inkBounds(layout, nib);
  const size = pngSize(b);
  const canvas = document.createElement("canvas");
  canvas.width = size.width;
  canvas.height = size.height;
  const ctx = canvas.getContext("2d")!;
  if (background) {
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, size.width, size.height);
  }
  ctx.setTransform(PNG_SCALE, 0, 0, PNG_SCALE, -b.x * PNG_SCALE, -b.y * PNG_SCALE);
  ctx.fillStyle = css(ink);
  for (const stroke of layout.strokes) ctx.fill(new Path2D(strokePath(stroke, nib)));
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("PNG encoding failed"))), "image/png"),
  );
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** A readable file name from the written text, e.g. "thank-you-for-everything". */
export function fileStem(text: string): string {
  const slug = text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48);
  return slug || "handwriting";
}
