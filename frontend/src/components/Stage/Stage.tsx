import { useLayoutEffect, useRef } from "react";
import type { Size } from "../../hooks/useElementSize";
import type { InkPoint } from "../../ink/pen";
import { InkPlayer, type InkColors } from "../../ink/player";
import "./Stage.css";

/** A request to write from the first stroke. A new object starts the pen again. */
export interface Performance {
  /** Fade out what is on the stage first, rather than clearing it. */
  fade: boolean;
}

interface StageProps {
  text: string;
  size: Size;
  strokes: InkPoint[][];
  colors: InkColors;
  speed: number;
  performance: Performance;
  /** A new line is on its way, so this one steps back. */
  waiting: boolean;
}

/** The handwriting, writing itself across the page. */
export default function Stage({ text, size, strokes, colors, speed, performance, waiting }: StageProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const player = useRef<InkPlayer | null>(null);
  const performed = useRef<Performance | null>(null);

  useLayoutEffect(() => {
    player.current = new InkPlayer(canvas.current!);
    return () => {
      player.current?.stop();
      performed.current = null;
    };
  }, []);

  useLayoutEffect(() => player.current?.resize(size.width, size.height), [size.width, size.height]);
  useLayoutEffect(() => player.current?.setColors(colors), [colors]);
  useLayoutEffect(() => player.current?.setRate(speed), [speed]);
  useLayoutEffect(() => {
    if (performed.current === performance) player.current?.setInk(strokes);
    else player.current?.play(strokes, performance.fade);
    performed.current = performance;
  }, [strokes, performance]);

  return <canvas ref={canvas} className="ink" data-waiting={waiting} role="img" aria-label={`Handwriting: ${text}`} />;
}
