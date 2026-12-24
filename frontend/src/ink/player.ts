import { last } from "./handwriting";
import { css, dryInk, mix, type InkPoint, type RGB } from "./pen";

export interface InkColors {
  ink: RGB;
  paper: RGB;
  /** What fresh ink leans towards while it is still wet. */
  sheen: RGB;
}

/** How long fresh ink keeps its sheen, in ms of playback. */
const DRY_MS = 900;
const SHEEN = 0.35;
/** The beat before the pen starts, during which the previous writing fades. */
const LEAD_IN_MS = 260;
const MAX_PIXEL_RATIO = 3;

interface Segment {
  from: InkPoint;
  to: InkPoint;
}

/** Draws one short piece of a stroke. Round caps make neighbours join smoothly. */
export function drawSegment(ctx: CanvasRenderingContext2D, { from, to }: Segment, color: string) {
  ctx.strokeStyle = color;
  ctx.lineWidth = (from.width + to.width) / 2;
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  // A dot is a line of no length, which some browsers skip.
  ctx.lineTo(to.x + (from === to ? 0.01 : 0), to.y);
  ctx.stroke();
}

export function segmentsOf(strokes: InkPoint[][]): Segment[] {
  return strokes.flatMap((stroke) => stroke.map((to, i) => ({ from: stroke[Math.max(0, i - 1)], to })));
}

/**
 * Plays inked handwriting onto a canvas. Progress follows elapsed time, never
 * the frame count, so the pace is the same on every display. Dried ink is kept
 * on its own layer, so each frame only redraws what is still wet.
 */
export class InkPlayer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private dry = document.createElement("canvas");
  private dryCtx = this.dry.getContext("2d")!;
  /** Number of segments already on the dry layer. */
  private dried = 0;
  private fading: HTMLCanvasElement | null = null;
  private segments: Segment[] = [];
  private colors: InkColors = { ink: [0, 0, 0], paper: [255, 255, 255], sheen: [255, 255, 255] };
  private rate = 1;
  /** Playback position in ms; negative during the lead-in. */
  private position = 0;
  private frame = 0;
  private lastTick = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
  }

  /** Sizes the canvas to a CSS box. The writing's 0,0 is centred across it, `middle` px from the top. */
  resize(width: number, height: number, middle: number) {
    const ratio = Math.min(MAX_PIXEL_RATIO, window.devicePixelRatio || 1);
    for (const canvas of [this.canvas, this.dry]) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      const ctx = canvas.getContext("2d")!;
      ctx.setTransform(ratio, 0, 0, ratio, canvas.width / 2, middle * ratio);
      ctx.lineCap = "round";
    }
    this.fading = null;
    this.redraw();
  }

  /** Swaps in new ink at the current moment, so writing in progress carries on. */
  setInk(strokes: InkPoint[][]) {
    const wasFinished = this.frame === 0;
    this.segments = segmentsOf(strokes);
    if (wasFinished) this.position = this.end();
    this.redraw();
  }

  setColors(colors: InkColors) {
    this.colors = colors;
    this.redraw();
  }

  setRate(rate: number) {
    this.rate = rate;
  }

  /** Writes `strokes` from the first one. With `fade`, what's on the canvas fades away first. */
  play(strokes: InkPoint[][], fade: boolean) {
    this.stop();
    if (fade) {
      this.fading = document.createElement("canvas");
      this.fading.width = this.canvas.width;
      this.fading.height = this.canvas.height;
      if (this.canvas.width && this.canvas.height) this.fading.getContext("2d")!.drawImage(this.canvas, 0, 0);
    }
    this.segments = segmentsOf(strokes);
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      this.position = this.end();
      this.redraw();
      return;
    }
    this.position = -LEAD_IN_MS;
    this.redraw();
    this.lastTick = performance.now();
    this.frame = requestAnimationFrame(this.tick);
  }

  stop() {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.fading = null;
  }

  private tick = (now: number) => {
    // The lead-in always takes the same time; only the writing speeds up or slows down.
    this.position += Math.max(0, now - this.lastTick) * (this.position < 0 ? 1 : this.rate);
    this.lastTick = now;
    this.draw();
    if (this.position < this.end()) this.frame = requestAnimationFrame(this.tick);
    else this.stop();
  };

  private end() {
    return this.segments.length > 0 ? last(this.segments).to.t + DRY_MS : 0;
  }

  private redraw() {
    this.clear(this.dryCtx);
    this.dried = 0;
    this.draw();
  }

  private clear(ctx: CanvasRenderingContext2D) {
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    ctx.restore();
  }

  private copy(source: HTMLCanvasElement, alpha: number) {
    if (source.width === 0 || source.height === 0) return;
    this.ctx.save();
    this.ctx.setTransform(1, 0, 0, 1, 0, 0);
    this.ctx.globalAlpha = alpha;
    this.ctx.drawImage(source, 0, 0);
    this.ctx.restore();
  }

  private draw() {
    const { ink, paper, sheen } = this.colors;
    this.clear(this.ctx);
    if (this.position < 0) {
      if (this.fading) this.copy(this.fading, (this.position / LEAD_IN_MS) ** 2);
      return;
    }

    while (this.dried < this.segments.length && this.segments[this.dried].to.t + DRY_MS <= this.position) {
      const segment = this.segments[this.dried++];
      drawSegment(this.dryCtx, segment, css(dryInk(ink, paper, segment.to.flow)));
    }
    this.copy(this.dry, 1);
    for (let i = this.dried; i < this.segments.length && this.segments[i].to.t <= this.position; i++) {
      const segment = this.segments[i];
      const wetness = 1 - (this.position - segment.to.t) / DRY_MS;
      const dry = dryInk(ink, paper, segment.to.flow);
      drawSegment(this.ctx, segment, css(mix(dry, mix(ink, sheen, SHEEN), wetness)));
    }
  }
}
