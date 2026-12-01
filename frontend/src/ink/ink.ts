/**
 * Ink rendering: variable-width outlines for placed strokes, drawn the same
 * way on screen, into PNG exports and into SVG exports.
 */
import { getStroke } from "perfect-freehand";
import { last, type HandwritingLayout, type PlacedStroke, type Point } from "./handwriting";

export type RGB = [number, number, number];

export interface InkStyle {
  /** Nib diameter in CSS pixels. */
  nib: number;
  /** Colour of ink as it leaves the nib. */
  wet: RGB;
  /** Colour the ink settles to once dry. */
  dry: RGB;
  /** How long fresh ink takes to dry, in ms. */
  dryMs: number;
}

export interface PlayOptions {
  /** Pause before the first stroke, in ms. */
  delay?: number;
  /** Fade the writing already on the canvas out during the delay. */
  fadeOut?: boolean;
}

const THINNING = 0.42;

/**
 * Dots and ticks (an i's dot, a short t-bar) are only a few samples long:
 * tapering or speed-thinning them would erase them, so they get a full nib.
 * Decided from the whole stroke so a stroke never changes mode mid-draw.
 */
function isShort(stroke: PlacedStroke, nib: number): boolean {
  const { points } = stroke;
  let length = 0;
  for (let i = 1; i < points.length; i++) {
    length += Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
  }
  return length < nib * 5;
}

/**
 * Pen samples are evenly spaced in time, so the distance between points is
 * the pen's speed: simulated pressure makes fast strokes finer and slow ones
 * fuller, the way ink flows from a real nib.
 */
function outline(points: Point[], nib: number, short: boolean): number[][] {
  return getStroke(
    points.map((p) => [p.x, p.y]),
    {
      size: nib,
      thinning: short ? 0 : THINNING,
      smoothing: 0.6,
      streamline: 0.2,
      simulatePressure: !short,
      // The pen tip is always round and never tapers on lift, so the shape
      // of a finished stroke never changes when the pen leaves the paper.
      start: { taper: short ? 0 : nib * 1.2, cap: true },
      end: { taper: 0, cap: true },
      last: true,
    },
  );
}

interface PathSink {
  moveTo(x: number, y: number): void;
  quadraticCurveTo(cx: number, cy: number, x: number, y: number): void;
  closePath(): void;
}

/** Traces a closed outline through quadratic midpoints. */
function traceOutline(points: number[][], sink: PathSink) {
  const n = points.length;
  if (n < 2) return;
  sink.moveTo(points[0][0], points[0][1]);
  for (let i = 0; i < n; i++) {
    const [x0, y0] = points[i];
    const [x1, y1] = points[(i + 1) % n];
    sink.quadraticCurveTo(x0, y0, (x0 + x1) / 2, (y0 + y1) / 2);
  }
  sink.closePath();
}

function outlinePath2D(points: number[][]): Path2D {
  const path = new Path2D();
  traceOutline(points, path);
  return path;
}

/** SVG path data for a finished stroke, identical in shape to what the canvas draws. */
export function strokePath(stroke: PlacedStroke, nib: number): string {
  const f = (v: number) => Math.round(v * 100) / 100;
  let d = "";
  traceOutline(outline(stroke.points, nib, isShort(stroke, nib)), {
    moveTo: (x, y) => (d += `M${f(x)},${f(y)}`),
    quadraticCurveTo: (cx, cy, x, y) => (d += `Q${f(cx)},${f(cy)} ${f(x)},${f(y)}`),
    closePath: () => (d += "Z"),
  });
  return d;
}

function mix(a: RGB, b: RGB, t: number): string {
  const c = (i: number) => Math.round(a[i] + (b[i] - a[i]) * t);
  return `rgb(${c(0)},${c(1)},${c(2)})`;
}

const rgb = (c: RGB) => `rgb(${c[0]},${c[1]},${c[2]})`;
const easeOut = (t: number) => 1 - (1 - t) ** 3;

/** The written part of a stroke at time `t`, ending at an interpolated pen position. */
function partialPoints(stroke: PlacedStroke, t: number): Point[] {
  const { points, times } = stroke;
  let i = 0;
  while (i < times.length - 1 && times[i + 1] <= t) i++;
  const written = points.slice(0, i + 1);
  if (i < times.length - 1) {
    const k = (t - times[i]) / (times[i + 1] - times[i]);
    const a = points[i];
    const b = points[i + 1];
    written.push({ x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k });
  }
  return written;
}

type PlayerState = "empty" | "writing" | "written";

/**
 * Plays a handwriting layout onto a canvas. Time-based: progress is derived
 * from elapsed time, never from frame count, so pace is the same on every
 * display and pen positions between samples are interpolated for every frame.
 * The animation loop stops as soon as the last stroke has dried.
 */
export class InkPlayer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private layout: HandwritingLayout | null = null;
  private style: InkStyle;
  private short: boolean[] = [];
  private paths: Path2D[] = [];
  private state: PlayerState = "empty";
  private startedAt = 0;
  private delay = 0;
  private fading: HTMLCanvasElement | null = null;
  private frame = 0;
  private viewport = "";

  constructor(canvas: HTMLCanvasElement, style: InkStyle) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
    this.style = style;
  }

  /**
   * Sizes the canvas to a CSS box at the device's pixel ratio. `originX` and
   * `originY` give the layout coordinate shown at the canvas's top-left corner,
   * so the canvas can frame just the ink.
   */
  resize(width: number, height: number, originX = 0, originY = 0) {
    const dpr = window.devicePixelRatio || 1;
    // Resizing clears the canvas; skip it when nothing changed so writing on
    // screen survives (and can fade out on replay).
    const viewport = [width, height, originX, originY, dpr].join();
    if (viewport === this.viewport) return;
    this.viewport = viewport;
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.canvas.style.width = `${width}px`;
    this.canvas.style.height = `${height}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, -originX * dpr, -originY * dpr);
    this.draw();
  }

  /**
   * Shows a layout. Writing in progress carries on from the same moment
   * (used when the writing re-wraps on resize); otherwise it appears finished.
   */
  setLayout(layout: HandwritingLayout | null) {
    this.layout = layout;
    this.prepare();
    if (!layout || layout.strokes.length === 0) {
      this.stop("empty");
    } else if (this.state === "writing") {
      this.loop();
    } else {
      this.finish();
    }
  }

  setStyle(style: InkStyle) {
    const nibChanged = style.nib !== this.style.nib;
    this.style = style;
    if (nibChanged) this.prepare();
    this.draw();
  }

  /**
   * Writes a layout from its first stroke. With `fadeOut`, whatever is on the
   * canvas now fades away during the delay before the pen starts.
   */
  play(layout: HandwritingLayout, { delay = 0, fadeOut = false }: PlayOptions = {}) {
    const fading = fadeOut && this.state !== "empty" ? this.snapshot() : null;
    this.layout = layout;
    this.prepare();
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      this.finish();
      return;
    }
    this.fading = fading;
    this.delay = delay;
    this.startedAt = performance.now();
    this.state = "writing";
    this.draw();
    this.loop();
  }

  /** Jumps to the finished, dry writing. */
  finish() {
    if (!this.layout) return;
    this.delay = 0;
    this.fading = null;
    this.startedAt = performance.now() - this.layout.duration - this.style.dryMs;
    this.stop("written");
  }

  dispose() {
    cancelAnimationFrame(this.frame);
  }

  private loop() {
    cancelAnimationFrame(this.frame);
    const tick = () => {
      this.draw();
      const end = (this.layout?.duration ?? 0) + this.style.dryMs;
      if (this.elapsed() < end) this.frame = requestAnimationFrame(tick);
      else this.state = "written";
    };
    this.frame = requestAnimationFrame(tick);
  }

  private stop(state: PlayerState) {
    cancelAnimationFrame(this.frame);
    this.state = state;
    this.draw();
  }

  /** Playback time in ms; negative during the delay before the first stroke. */
  private elapsed() {
    return this.state === "empty" ? 0 : performance.now() - this.startedAt - this.delay;
  }

  private prepare() {
    const strokes = this.layout?.strokes ?? [];
    this.short = strokes.map((s) => isShort(s, this.style.nib));
    this.paths = strokes.map((s, i) => outlinePath2D(outline(s.points, this.style.nib, this.short[i])));
  }

  private snapshot(): HTMLCanvasElement {
    const copy = document.createElement("canvas");
    copy.width = this.canvas.width;
    copy.height = this.canvas.height;
    copy.getContext("2d")!.drawImage(this.canvas, 0, 0);
    return copy;
  }

  private clear() {
    const { ctx, canvas } = this;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
  }

  private draw() {
    const { ctx, layout, style } = this;
    this.clear();
    if (!layout) return;
    const t = this.elapsed();

    if (t < 0) {
      // Lead-in: the previous writing lifts off the page before the pen starts.
      if (this.fading && this.delay > 0) {
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.globalAlpha = 1 - easeOut(Math.min(1, (t + this.delay) / this.delay));
        ctx.drawImage(this.fading, 0, 0);
        ctx.restore();
      }
      return;
    }
    this.fading = null;

    // Dry ink first, in one fill, so fresh strokes always land on top of it.
    const dry = new Path2D();
    const fresh: number[] = [];
    layout.strokes.forEach((stroke, i) => {
      if (stroke.times[0] > t) return;
      if (last(stroke.times) + style.dryMs <= t) dry.addPath(this.paths[i]);
      else fresh.push(i);
    });
    ctx.fillStyle = rgb(style.dry);
    ctx.fill(dry);

    for (const i of fresh) {
      const stroke = layout.strokes[i];
      const end = last(stroke.times);
      if (end <= t) {
        ctx.fillStyle = mix(style.wet, style.dry, easeOut((t - end) / style.dryMs));
        ctx.fill(this.paths[i]);
      } else {
        ctx.fillStyle = rgb(style.wet);
        ctx.fill(outlinePath2D(outline(partialPoints(stroke, t), style.nib, this.short[i])));
      }
    }
  }
}
