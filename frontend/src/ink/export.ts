/** Handwriting as files and as still pictures, drawn with the same ink as the stage. */
import type { Bounds, HandwritingLayout } from "./handwriting";
import { css, dryInk, type InkPoint, type RGB } from "./pen";
import { drawSegment, segmentsOf } from "./player";

/** Width or height of a PNG, whichever is longer, in pixels. */
const PNG_SIZE = 2400;

/** Shades of dry ink used in SVG, where each one is a separate path. */
const SHADES = 5;

/** Ink points per SVG outline piece. Short pieces stay solid where a stroke doubles back. */
const PIECE = 12;

export interface Picture {
  strokes: InkPoint[][];
  /** The writing's extent plus a margin. */
  bounds: Bounds;
}

export function framePicture({ bounds, pitch }: HandwritingLayout, strokes: InkPoint[][]): Picture {
  const margin = pitch * 0.14;
  return {
    strokes,
    bounds: {
      x: bounds.x - margin,
      y: bounds.y - margin,
      width: bounds.width + margin * 2,
      height: bounds.height + margin * 2,
    },
  };
}

const f = (v: number) => String(Math.round(v * 100) / 100);

/** A closed outline around a short run of ink, round at both ends. */
function outline(points: InkPoint[]): string {
  const first = points[0];
  const end = points[points.length - 1];
  if (points.length === 1) {
    const r = first.width / 2;
    return `M${f(first.x - r)} ${f(first.y)}a${f(r)} ${f(r)} 0 1 0 ${f(r * 2)} 0a${f(r)} ${f(r)} 0 1 0 ${f(-r * 2)} 0Z`;
  }
  const left: string[] = [];
  const right: string[] = [];
  points.forEach((p, i) => {
    const a = points[Math.max(0, i - 1)];
    const b = points[Math.min(points.length - 1, i + 1)];
    const length = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const nx = ((a.y - b.y) / length) * (p.width / 2);
    const ny = ((b.x - a.x) / length) * (p.width / 2);
    left.push(`${f(p.x + nx)} ${f(p.y + ny)}`);
    right.unshift(`${f(p.x - nx)} ${f(p.y - ny)}`);
  });
  const cap = (p: InkPoint, to: string) => `A${f(p.width / 2)} ${f(p.width / 2)} 0 0 0 ${to}`;
  return `M${left.join("L")}${cap(end, right[0])}L${right.slice(1).join("L")}${cap(first, left[0])}Z`;
}

/** The writing as SVG path data, one entry per shade of ink. */
export function inkShapes(strokes: InkPoint[][]): { flow: number; d: string }[] {
  const shapes = Array.from({ length: SHADES }, (_, i) => ({ flow: i / (SHADES - 1), d: "" }));
  const shade = (p: InkPoint) => Math.round(p.flow * (SHADES - 1));
  for (const stroke of strokes) {
    let from = 0;
    for (let i = 1; i <= stroke.length; i++) {
      if (i < stroke.length && i - from < PIECE && shade(stroke[i]) === shade(stroke[from])) continue;
      // Each piece reaches the next one's first point, so no gap shows between them.
      shapes[shade(stroke[from])].d += outline(stroke.slice(from, i + 1));
      from = i;
    }
  }
  return shapes.filter((shape) => shape.d);
}

export const viewBox = ({ x, y, width, height }: Bounds) => [x, y, width, height].map(f).join(" ");

/** `background` is null for a transparent file, whose ink is mixed as if on `paper`. */
export function handwritingSvg({ strokes, bounds }: Picture, ink: RGB, paper: RGB, background: RGB | null): string {
  const [x, y, w, h] = viewBox(bounds).split(" ");
  const fill = background ? `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${css(background)}"/>` : "";
  const paths = inkShapes(strokes).map(({ flow, d }) => `<path fill="${css(dryInk(ink, paper, flow))}" d="${d}"/>`);
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="${x} ${y} ${w} ${h}">` +
    `${fill}${paths.join("")}</svg>`
  );
}

export function handwritingPng({ strokes, bounds }: Picture, ink: RGB, paper: RGB, background: RGB | null): Promise<Blob> {
  const scale = PNG_SIZE / Math.max(bounds.width, bounds.height);
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil(bounds.width * scale);
  canvas.height = Math.ceil(bounds.height * scale);
  const ctx = canvas.getContext("2d")!;
  if (background) {
    ctx.fillStyle = css(background);
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  ctx.setTransform(scale, 0, 0, scale, -bounds.x * scale, -bounds.y * scale);
  ctx.lineCap = "round";
  for (const segment of segmentsOf(strokes)) drawSegment(ctx, segment, css(dryInk(ink, paper, segment.to.flow)));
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
