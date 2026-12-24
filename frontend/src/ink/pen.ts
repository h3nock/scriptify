/**
 * The fountain pen: turns a stroke's path and timing into ink, the same way
 * for the screen and for exports.
 *
 * Its width answers to the three things a real nib does: how fast the hand
 * moves (slow presses and floods, fast skims), which way it travels (the nib
 * is wider across than along), and how it leaves the paper (a flick tapers, a
 * stop pools).
 */
import type { HandwritingLayout, TimedPoint } from "./handwriting";

export type RGB = [number, number, number];

export interface InkPoint extends TimedPoint {
  /** Line width here, in CSS pixels. */
  width: number;
  /** How much ink the nib lays down: 1 at a slow, full stroke, 0 at the fastest. */
  flow: number;
}

/** Ink points along a stroke per line height, close enough together to look continuous. */
const POINTS_PER_PITCH = 110;

/** Pen speeds, in line heights per ms, between which a stroke goes from full to skimming. */
const SLOW = 0.0012;
const FAST = 0.0095;

/** The nib's angle to the paper, in radians. */
const NIB_ANGLE = 0.7;

/** How far the fastest strokes fade towards the paper. */
const FADE = 0.3;

function smoothstep(from: number, to: number, value: number): number {
  const t = Math.min(1, Math.max(0, (value - from) / (to - from)));
  return t * t * (3 - 2 * t);
}

/** Gaussian smoothing that holds the end values. */
function smooth(values: number[], sigma: number): number[] {
  const reach = Math.ceil(sigma * 2.5);
  const weights = Array.from({ length: reach * 2 + 1 }, (_, i) => Math.exp(-((i - reach) ** 2) / (2 * sigma * sigma)));
  const total = weights.reduce((sum, w) => sum + w, 0);
  const end = values.length - 1;
  return values.map((_, i) =>
    weights.reduce((sum, w, k) => sum + w * values[Math.min(end, Math.max(0, i + k - reach))], 0) / total,
  );
}

/** Catmull-Rom interpolation between b and c. */
function spline(a: number, b: number, c: number, d: number, u: number): number {
  return 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u * u * u);
}

function inkStroke(stroke: TimedPoint[], pitch: number, nib: number, seed: number): InkPoint[] {
  const path = stroke.filter(
    (p, i) => i === 0 || Math.hypot(p.x - stroke[i - 1].x, p.y - stroke[i - 1].y) > pitch * 0.003,
  );
  if (path.length === 1) return [{ ...path[0], width: nib * 1.1, flow: 1 }];

  let xs: number[] = [];
  let ys: number[] = [];
  let speeds: number[] = [];
  const times: number[] = [];
  const end = path.length - 1;
  for (let i = 0; i < end; i++) {
    const [a, b, c, d] = [path[Math.max(0, i - 1)], path[i], path[i + 1], path[Math.min(end, i + 2)]];
    const length = Math.hypot(c.x - b.x, c.y - b.y);
    const steps = Math.max(1, Math.ceil((length / pitch) * POINTS_PER_PITCH));
    for (let j = 0; j < steps; j++) {
      const u = j / steps;
      xs.push(spline(a.x, b.x, c.x, d.x, u));
      ys.push(spline(a.y, b.y, c.y, d.y, u));
      times.push(b.t + (c.t - b.t) * u);
      speeds.push(length / pitch / Math.max(1, c.t - b.t));
    }
  }
  xs.push(path[end].x);
  ys.push(path[end].y);
  times.push(path[end].t);
  speeds.push(speeds[speeds.length - 1]);

  xs = smooth(xs, 3);
  ys = smooth(ys, 3);
  speeds = smooth(speeds, 7);

  const n = xs.length;
  const landing = smoothstep(0.002, 0.007, speeds[Math.min(n - 1, 7)]);
  const flick = smoothstep(0.002, 0.007, speeds[Math.max(0, n - 8)]);
  const flows = speeds.map((speed) => 1 - smoothstep(SLOW, FAST, speed));
  const widths = flows.map((flow, i) => {
    const from = Math.max(0, i - 2);
    const to = Math.min(n - 1, i + 2);
    const heading = Math.atan2(ys[to] - ys[from], xs[to] - xs[from]);
    const across = 0.42 + 0.58 * Math.abs(Math.sin(heading + NIB_ANGLE)) ** 1.3;
    // No hand presses evenly; a slow waver keeps long strokes from looking ruled.
    const waver = 1 + 0.07 * Math.sin(i * 0.045 + seed * 2.3) + 0.03 * Math.sin(i * 0.13 + seed);
    const start = 1 - (0.38 + 0.2 * landing) * (1 - smoothstep(0, 9, i));
    const finish = 1 - (0.42 + 0.42 * flick) * (1 - smoothstep(0, 9 + 22 * flick, n - 1 - i));
    return nib * across * (0.4 + 0.84 * flow) * waver * start * finish;
  });
  const evened = smooth(widths, 4);
  return xs.map((x, i) => ({ x, y: ys[i], t: times[i], width: evened[i], flow: flows[i] }));
}

/** Inks a laid-out line. `nibRatio` is the nib's width as a fraction of the line height. */
export function inkHandwriting({ strokes, pitch }: HandwritingLayout, nibRatio: number): InkPoint[][] {
  return strokes.map((stroke, i) => inkStroke(stroke, pitch, pitch * nibRatio, i));
}

export function mix(a: RGB, b: RGB, t: number): RGB {
  return a.map((c, i) => Math.round(c + (b[i] - c) * t)) as RGB;
}

export const css = (c: RGB) => `rgb(${c.join(",")})`;

/** Ink of a given flow once it has dried: thinner ink lets more of the paper through. */
export function dryInk(ink: RGB, paper: RGB, flow: number): RGB {
  return mix(ink, paper, (1 - flow) * FADE);
}
