import hello from "./assets/strokes/hello.json";
import type { RawStrokes } from "./ink/handwriting";

/** One line of model output and the request that produced it. */
export interface Writing {
  text: string;
  /** Neatness it was written with. */
  bias: number;
  strokes: RawStrokes;
}

/** The line on the artboard when the page opens: real model output, bundled so it writes itself straight away. */
export const DEFAULT_WRITING: Writing = { text: "Hello", bias: 2, strokes: hello };
