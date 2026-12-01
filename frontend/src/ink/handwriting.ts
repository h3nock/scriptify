/**
 * Handwriting geometry: turns the model's raw pen samples into strokes laid
 * out on ruled lines, with a playback time for every point.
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

interface Stroke {
  /** Points in model units, y pointing down. */
  points: Point[];
  /** Index of the stroke's first sample in the raw sequence. */
  start: number;
}

export interface PlacedStroke {
  /** Points in CSS pixels, relative to the layout's top-left corner. */
  points: Point[];
  /** Playback time of each point, in ms from the start of the writing. */
  times: number[];
}

export interface HandwritingLayout {
  strokes: PlacedStroke[];
  /** Number of ruled lines the writing occupies. */
  lines: number;
  /** Width of the widest line, in CSS pixels. */
  width: number;
  /** Total height in CSS pixels: one pitch above the first baseline per line, plus one below the last. */
  height: number;
  /** Total playback time in ms at the timing used to build the layout. */
  duration: number;
}

export interface LayoutOptions {
  /** Distance between ruled lines, in CSS pixels. */
  pitch: number;
  /** Widest a line of writing may get before words wrap, in CSS pixels. */
  measure: number;
  /** Time per pen sample, in ms. */
  msPerPoint: number;
}

/**
 * Model units per ruled line. The model's writing is consistent in size:
 * ascenders reach ~16 units above the baseline and descenders ~13 below,
 * so 30 units per line lets wrapped lines sit close without colliding.
 */
const UNITS_PER_PITCH = 30;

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

export function parseStrokes(raw: RawStrokes): Stroke[] {
  const strokes: Stroke[] = [];
  let points: Point[] = [];
  let start = 0;

  const flush = () => {
    if (points.length > 0) strokes.push({ points, start });
    points = [];
  };

  raw.forEach((sample, index) => {
    const [x, y, penUp] = sample;
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      flush();
      return;
    }
    if (points.length === 0) start = index;
    points.push({ x, y: -y });
    if (penUp >= 0.5) flush();
  });
  flush();

  return strokes;
}

interface Word {
  strokes: Stroke[];
  minX: number;
  maxX: number;
  /** Local low points of the word's strokes (y down), used to find the baseline. */
  bottoms: number[];
}

function strokeBottoms(points: Point[]): number[] {
  const bottoms: number[] = [];
  for (let i = 1; i < points.length - 1; i++) {
    const y = points[i].y;
    if (y > points[i - 1].y && y >= points[i + 1].y) bottoms.push(y);
  }
  return bottoms;
}

export function last<T>(items: readonly T[]): T {
  return items[items.length - 1];
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Groups strokes into words by clustering their horizontal extents. */
function groupWords(strokes: Stroke[]): Word[] {
  const spans = strokes
    .map((stroke) => {
      const xs = stroke.points.map((p) => p.x);
      return { stroke, minX: Math.min(...xs), maxX: Math.max(...xs) };
    })
    .sort((a, b) => a.minX - b.minX);

  const words: Word[] = [];
  for (const span of spans) {
    const word = words[words.length - 1];
    if (word && span.minX - word.maxX <= WORD_GAP) {
      word.strokes.push(span.stroke);
      word.maxX = Math.max(word.maxX, span.maxX);
    } else {
      words.push({ strokes: [span.stroke], minX: span.minX, maxX: span.maxX, bottoms: [] });
    }
  }

  for (const word of words) {
    word.bottoms = word.strokes.flatMap((s) => strokeBottoms(s.points));
    if (word.bottoms.length === 0) {
      word.bottoms = [Math.max(...word.strokes.flatMap((s) => s.points.map((p) => p.y)))];
    }
  }
  return words;
}

/**
 * Lays the writing out on ruled lines at a constant size, wrapping between
 * words when a line would exceed the measure. Each line's baseline is set on
 * its rule; words keep their natural drift relative to one another.
 */
export function layoutHandwriting(raw: RawStrokes, options: LayoutOptions): HandwritingLayout {
  const { pitch, measure, msPerPoint } = options;
  const strokes = parseStrokes(raw);
  if (strokes.length === 0) {
    return { strokes: [], lines: 0, width: 0, height: 0, duration: 0 };
  }

  const words = groupWords(strokes);
  const widestWord = Math.max(...words.map((w) => w.maxX - w.minX));
  // Constant writing size, shrunk only if a single word can't fit the measure.
  const scale = Math.min(pitch / UNITS_PER_PITCH, measure / widestWord);

  // Greedy line breaking that keeps each word's natural spacing.
  const lines: { word: Word; x: number }[][] = [[]];
  let cursor = 0;
  words.forEach((word, i) => {
    const width = (word.maxX - word.minX) * scale;
    const gap = i === 0 ? 0 : (word.minX - words[i - 1].maxX) * scale;
    const line = lines[lines.length - 1];
    if (line.length > 0 && cursor + gap + width > measure) {
      lines.push([{ word, x: 0 }]);
      cursor = width;
    } else {
      const x = line.length === 0 ? 0 : cursor + gap;
      line.push({ word, x });
      cursor = x + width;
    }
  });

  const placement = new Map<Stroke, { dx: number; dy: number }>();
  let width = 0;
  lines.forEach((line, lineIndex) => {
    const baseline = median(line.flatMap(({ word }) => word.bottoms));
    const ruleY = (lineIndex + 1) * pitch;
    for (const { word, x } of line) {
      const offset = { dx: x - word.minX * scale, dy: ruleY - baseline * scale };
      for (const stroke of word.strokes) placement.set(stroke, offset);
      width = Math.max(width, x + (word.maxX - word.minX) * scale);
    }
  });

  // Timing follows the original sample order, with a short pause per pen lift.
  let pause = 0;
  const placed = strokes.map((stroke, i) => {
    if (i > 0) {
      const prev = last(strokes[i - 1].points);
      const next = stroke.points[0];
      const travel = Math.hypot(next.x - prev.x, next.y - prev.y);
      pause += Math.min(LIFT_PAUSE_MAX, Math.max(LIFT_PAUSE_MIN, travel * LIFT_PAUSE_PER_UNIT));
    }
    const { dx, dy } = placement.get(stroke)!;
    return {
      points: stroke.points.map((p) => ({ x: p.x * scale + dx, y: p.y * scale + dy })),
      times: stroke.points.map((_, j) => (stroke.start + j + pause) * msPerPoint),
    };
  });

  return {
    strokes: placed,
    lines: lines.length,
    width,
    height: (lines.length + 1) * pitch,
    duration: last(last(placed).times),
  };
}
