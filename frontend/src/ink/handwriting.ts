/**
 * Handwriting geometry: turns the model's raw pen samples into strokes laid
 * out to fill a box, with a playback time for every point.
 *
 * The API returns absolute samples `[x, y, penUp]` in model units, y pointing
 * up, where `penUp = 1` marks the last sample of a stroke. The samples come
 * from IAM On-Line pen recordings, which are taken at a fixed rate, so equal
 * time per sample reproduces the writer's own pen speed.
 */

export type RawStrokes = number[][];

export interface Point {
  x: number;
  y: number;
}

/** A pen position and the moment, in ms from the start, the pen reaches it. */
export interface TimedPoint extends Point {
  t: number;
}

interface Sample extends Point {
  /** Position in the raw sequence, which is also its time in samples. */
  index: number;
}

export interface Bounds extends Point {
  width: number;
  height: number;
}

export interface HandwritingLayout {
  strokes: TimedPoint[][];
  /** Size of the writing: the distance between two lines, in CSS pixels. */
  pitch: number;
  /** Extent of the pen's path, in CSS pixels. The layout is centred on 0,0. */
  bounds: Bounds;
}

/** Milliseconds per pen sample, roughly the writer's own pace of 5 letters a second. */
const MS_PER_SAMPLE = 7;

/**
 * Model units per line. The model's writing is consistent in size: ascenders
 * reach ~16 units above the baseline and descenders ~13 below, so 30 units per
 * line lets wrapped lines sit close without colliding.
 */
const UNITS_PER_PITCH = 30;

/** Largest writing, in CSS pixels per line, so a short word doesn't fill a wall. */
const MAX_PITCH = 330;

/** An extra line must make the writing at least this much bigger to be worth breaking for. */
const WRAP_GAIN = 1.25;

/**
 * Horizontal gap, in model units, that separates two words. Measured on
 * generated samples: gaps between words are 5.5–13 units, gaps between pen
 * lifts inside a word are at most ~4.1.
 */
const WORD_GAP = 4.6;

/** Pause after a pen lift, in samples, scaled by how far the pen travels. */
const LIFT_PAUSE_MIN = 3;
const LIFT_PAUSE_MAX = 14;
const LIFT_PAUSE_PER_UNIT = 0.8;

/** A pen lift this short, in model units, that carries straight on isn't a real lift. */
const SKIP_GAP = 3.2;
const SKIP_STRAIGHTNESS = 0.8;

export function last<T>(items: readonly T[]): T {
  return items[items.length - 1];
}

const distance = (a: Point, b: Point) => Math.hypot(b.x - a.x, b.y - a.y);

/** Cosine of the angle between the directions a→b and c→d. */
function alignment(a: Point, b: Point, c: Point, d: Point): number {
  const dot = (b.x - a.x) * (d.x - c.x) + (b.y - a.y) * (d.y - c.y);
  return dot / (distance(a, b) * distance(c, d) || 1);
}

/** Whether `next` picks up where `stroke` left off: the model sometimes lifts the pen for an instant mid-stroke. */
function continues(stroke: Sample[], next: Sample[]): boolean {
  if (stroke.length < 2 || next.length < 2) return false;
  const [before, end] = stroke.slice(-2);
  const [start, after] = next;
  return (
    distance(end, start) < SKIP_GAP &&
    alignment(before, end, end, start) > SKIP_STRAIGHTNESS &&
    alignment(end, start, start, after) > SKIP_STRAIGHTNESS
  );
}

function parseStrokes(raw: RawStrokes): Sample[][] {
  const strokes: Sample[][] = [];
  let points: Sample[] = [];

  const flush = () => {
    if (points.length > 0) {
      const previous = strokes.length > 0 ? last(strokes) : null;
      if (previous && continues(previous, points)) previous.push(...points);
      else strokes.push(points);
    }
    points = [];
  };

  raw.forEach(([x, y, penUp], index) => {
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      flush();
      return;
    }
    points.push({ x, y: -y, index });
    if (penUp >= 0.5) flush();
  });
  flush();

  return strokes;
}

interface Word {
  strokes: Sample[][];
  minX: number;
  maxX: number;
}

/** Groups strokes into words by clustering their horizontal extents. */
function groupWords(strokes: Sample[][]): Word[] {
  const spans = strokes
    .map((stroke) => {
      const xs = stroke.map((p) => p.x);
      return { stroke, minX: Math.min(...xs), maxX: Math.max(...xs) };
    })
    .sort((a, b) => a.minX - b.minX);

  const words: Word[] = [];
  for (const { stroke, minX, maxX } of spans) {
    const word = last(words);
    if (word && minX - word.maxX <= WORD_GAP) {
      word.strokes.push(stroke);
      word.maxX = Math.max(word.maxX, maxX);
    } else {
      words.push({ strokes: [stroke], minX, maxX });
    }
  }
  return words;
}

const lineWidth = (line: Word[]) => last(line).maxX - line[0].minX;

/** Splits words over at most `count` lines of about equal width. */
function breakLines(words: Word[], count: number): Word[][] {
  // A little slack stops a line that is nearly full from pushing its last word down alone.
  const target = (lineWidth(words) / count) * 1.12;
  const lines: Word[][] = [[]];
  for (const word of words) {
    const line = last(lines);
    if (line.length > 0 && lines.length < count && word.maxX - line[0].minX > target) lines.push([word]);
    else line.push(word);
  }
  return lines;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[sorted.length >> 1];
}

/** The line's baseline: the usual height at which its strokes bottom out. */
function baseline(line: Word[]): number {
  const strokes = line.flatMap((word) => word.strokes);
  const bottoms = strokes.flatMap((points) =>
    points
      .slice(1, -1)
      .filter((p, i) => p.y > points[i].y && p.y >= points[i + 2].y)
      .map((p) => p.y),
  );
  return median(bottoms.length > 0 ? bottoms : strokes.map((points) => Math.max(...points.map((p) => p.y))));
}

function boundsOf(points: Point[]): Bounds {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const { x, y } of points) {
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  }
  return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
}

/**
 * Lays the writing out as large as it goes in a `width` × `height` box,
 * breaking between words when more lines make it clearly bigger. Null when
 * there is nothing to draw.
 */
export function layoutHandwriting(raw: RawStrokes, width: number, height: number): HandwritingLayout | null {
  const strokes = parseStrokes(raw);
  if (strokes.length === 0) return null;
  const words = groupWords(strokes);

  let lines: Word[][] = [];
  let scale = 0;
  for (let count = 1; count <= words.length; count++) {
    const candidate = breakLines(words, count);
    const fit = Math.min(
      width / Math.max(1, ...candidate.map(lineWidth)),
      height / (candidate.length * UNITS_PER_PITCH),
      MAX_PITCH / UNITS_PER_PITCH,
    );
    if (fit > scale * WRAP_GAIN) {
      lines = candidate;
      scale = fit;
    }
  }

  const origin = new Map<Sample[], Point>();
  lines.forEach((line, i) => {
    const y = baseline(line) - i * UNITS_PER_PITCH;
    for (const stroke of line.flatMap((word) => word.strokes)) origin.set(stroke, { x: line[0].minX, y });
  });

  // Timing follows the original sample order, with a short pause per pen lift.
  let pause = 0;
  const placed = strokes.map((stroke, i) => {
    if (i > 0) {
      const travel = distance(last(strokes[i - 1]), stroke[0]);
      pause += Math.min(LIFT_PAUSE_MAX, Math.max(LIFT_PAUSE_MIN, travel * LIFT_PAUSE_PER_UNIT));
    }
    const { x, y } = origin.get(stroke)!;
    return stroke.map((p) => ({
      x: (p.x - x) * scale,
      y: (p.y - y) * scale,
      t: (p.index + pause) * MS_PER_SAMPLE,
    }));
  });

  const extent = boundsOf(placed.flat());
  const dx = extent.x + extent.width / 2;
  const dy = extent.y + extent.height / 2;
  return {
    strokes: placed.map((stroke) => stroke.map((p) => ({ ...p, x: p.x - dx, y: p.y - dy }))),
    pitch: scale * UNITS_PER_PITCH,
    bounds: { ...extent, x: extent.x - dx, y: extent.y - dy },
  };
}
