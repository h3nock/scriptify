/**
 * The characters the model was trained to write (`dataset.alphabet_string` in
 * ml/config/config.yaml). The API encodes anything else as end-of-text, which
 * silently cuts the line short, so the composer catches it first.
 */
const ALPHABET = new Set(
  " !\"#'()+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
);

/** Longest line the hosted demo accepts (the API allows 40). */
export const MAX_CHARS = 30;

/** Keyboard substitutions (phones curl quotes as you type) mapped to what the pen knows. */
const SUBSTITUTES: Record<string, string> = {
  "\u2018": "'",
  "\u2019": "'",
  "\u201C": '"',
  "\u201D": '"',
  "\u2013": "-",
  "\u2014": "-",
  "\u00A0": " ",
};

export function normalizeLine(text: string): string {
  return text.replace(/[\u2018\u2019\u201C\u201D\u2013\u2014\u00A0]/g, (c) => SUBSTITUTES[c]);
}

/** Distinct characters in `text` the pen can't write, in order of appearance. */
export function unwritableCharacters(text: string): string[] {
  return [...new Set([...text].filter((c) => !ALPHABET.has(c)))];
}
