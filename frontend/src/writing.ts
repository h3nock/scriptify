import thankYou from "./assets/strokes/thank-you.json";
import type { RawStrokes } from "./ink/handwriting";

/** One line of model output and the text it says. */
export interface Writing {
  text: string;
  strokes: RawStrokes;
}

/** The line on the stage when the page opens: real model output, bundled so it writes itself straight away. */
export const DEFAULT_WRITING: Writing = { text: "Thank you for everything", strokes: thankYou };
