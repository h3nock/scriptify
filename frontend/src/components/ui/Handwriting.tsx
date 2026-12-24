import { useMemo } from "react";
import { inkShapes, viewBox, type Picture } from "../../ink/export";
import { css, dryInk, type RGB } from "../../ink/pen";

interface HandwritingProps {
  picture: Picture;
  ink: RGB;
  paper: RGB;
}

/** Finished handwriting as a still picture that scales to its box. */
export function Handwriting({ picture, ink, paper }: HandwritingProps) {
  const shapes = useMemo(() => inkShapes(picture.strokes), [picture]);
  return (
    <svg className="handwriting" viewBox={viewBox(picture.bounds)} aria-hidden="true">
      {shapes.map(({ flow, d }) => (
        <path key={flow} d={d} fill={css(dryInk(ink, paper, flow))} />
      ))}
    </svg>
  );
}
