import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { layoutHandwriting, type HandwritingLayout } from "../../ink/handwriting";
import { InkPlayer, type RGB } from "../../ink/ink";
import { inkBounds } from "../../ink/export";
import type { Background } from "../../hooks/useSettings";
import type { Writing } from "../../writing";
import { Button } from "../ui/controls";
import { ReplayIcon } from "../ui/icons";
import "./Artboard.css";

/** Average advance of one character in model units, for sizing the placeholder. */
const UNITS_PER_CHAR = 6.6;
const UNITS_PER_PITCH = 30;
/** How long fresh ink keeps its sheen. */
const DRY_MS = 700;
/** A new take waits for the artboard to finish resizing before the pen starts. */
const NEW_TAKE_DELAY_MS = 380;
/** On replay the previous writing fades out over this long first. */
const REPLAY_DELAY_MS = 260;
/** The toolbar row above the artboard plus its gap, in CSS px. */
const TOOLBAR_HEIGHT = 30;
/** Smallest writing size used to fit a short stage. */
const MIN_PITCH = 24;

interface ArtboardProps {
  writing: Writing;
  /** Text being written right now; shows a placeholder sized to it. */
  pending: string | null;
  nibRatio: number;
  ink: RGB;
  wet: RGB;
  msPerPoint: number;
  background: Background;
  /** Changes whenever the take should be written from the first stroke. */
  playToken: number;
  onReplay: () => void;
  onLayout: (layout: HandwritingLayout, nib: number) => void;
}

interface Frame {
  pitch: number;
  pad: number;
  /** Width available to the writing. */
  measure: number;
  /** Height available to the ink box; unbounded where the page scrolls. */
  room: number;
  /** Narrow screens: the artboard spans the column instead of hugging the ink. */
  fill: boolean;
}

function readFrame(stage: HTMLElement): Frame {
  const style = getComputedStyle(stage);
  const pitch = parseFloat(style.getPropertyValue("--pitch")) || 72;
  const pad = parseFloat(style.getPropertyValue("--art-pad")) || 32;
  const inset = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
  const fill = style.getPropertyValue("--art-fill").trim() === "1";
  const height = stage.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
  return {
    pitch,
    pad,
    fill,
    measure: Math.max(120, stage.clientWidth - inset - pad * 2),
    room: fill ? Infinity : Math.max(MIN_PITCH, height - TOOLBAR_HEIGHT - pad * 2),
  };
}

/** The pitch at which content `height` tall at `pitch` fits the frame's room. */
function fitPitch(frame: Frame, pitch: number, height: number): number {
  return height <= frame.room ? pitch : Math.max(MIN_PITCH, (pitch * frame.room) / height);
}

export default function Artboard(props: ArtboardProps) {
  const { writing, pending, nibRatio, ink, wet, msPerPoint, background, playToken, onReplay, onLayout } = props;
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const playerRef = useRef<InkPlayer | null>(null);
  const shown = useRef({ token: playToken, writing });
  const [frame, setFrame] = useState<Frame | null>(null);

  useLayoutEffect(() => {
    const stage = stageRef.current!;
    const measure = () => setFrame(readFrame(stage));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(stage);
    return () => observer.disconnect();
  }, []);

  // The writing keeps the frame's size unless the stage is too short for it;
  // then it shrinks until the ink fits. The nib scales with it.
  const fitted = useMemo(() => {
    if (!frame) return null;
    const at = (pitch: number) => {
      const nib = Math.max(1.2, pitch * nibRatio);
      const layout = layoutHandwriting(writing.strokes, { pitch, measure: frame.measure, msPerPoint });
      return { layout, nib, bounds: inkBounds(layout, nib) };
    };
    const full = at(frame.pitch);
    const pitch = fitPitch(frame, frame.pitch, full.bounds.height);
    return pitch === frame.pitch ? full : at(pitch);
  }, [writing.strokes, frame, msPerPoint, nibRatio]);
  const layout = fitted?.layout ?? null;
  const bounds = fitted?.bounds ?? null;
  const nib = fitted?.nib ?? 1;

  useEffect(() => {
    const player = new InkPlayer(canvasRef.current!, { nib, wet, dry: ink, dryMs: DRY_MS });
    playerRef.current = player;
    return () => player.dispose();
    // The player lives as long as the canvas; style and layout are pushed below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    playerRef.current?.setStyle({ nib, wet, dry: ink, dryMs: DRY_MS });
  }, [nib, ink, wet]);

  useEffect(() => {
    const player = playerRef.current;
    if (!player || !layout || !bounds) return;
    const replay = shown.current.token !== playToken;
    const switched = shown.current.writing !== writing;
    shown.current = { token: playToken, writing };
    if (replay && !switched) {
      // Snapshot what's on screen before the canvas is resized, so it can fade.
      player.play(layout, { delay: REPLAY_DELAY_MS, fadeOut: true });
      player.resize(bounds.width, bounds.height, bounds.x, bounds.y);
    } else {
      player.resize(bounds.width, bounds.height, bounds.x, bounds.y);
      if (replay) player.play(layout, { delay: NEW_TAKE_DELAY_MS });
      else {
        player.setLayout(layout);
        if (switched) player.finish();
      }
    }
    onLayout(layout, nib);
  }, [layout, bounds, playToken, writing, nib, onLayout]);

  const size = useMemo(() => {
    if (!frame) return null;
    if (pending !== null) {
      const estimate = (pitch: number) => {
        const full = pending.length * UNITS_PER_CHAR * (pitch / UNITS_PER_PITCH);
        const lines = Math.max(1, Math.ceil(full / frame.measure));
        return { full, lines, height: lines * pitch * 0.95 };
      };
      const first = estimate(frame.pitch);
      const pitch = fitPitch(frame, frame.pitch, first.height);
      const { full, lines, height } = pitch === frame.pitch ? first : estimate(pitch);
      return {
        width: (frame.fill ? frame.measure : Math.min(full, frame.measure)) + frame.pad * 2,
        height: height + frame.pad * 2,
        pitch,
        lines: Array.from({ length: lines }, (_, i) => Math.min(frame.measure, full - i * frame.measure)),
      };
    }
    if (!bounds) return null;
    const width = frame.fill ? frame.measure : bounds.width;
    return { width: width + frame.pad * 2, height: bounds.height + frame.pad * 2, pitch: frame.pitch, lines: [] };
  }, [frame, pending, bounds]);

  return (
    <div className="stage" ref={stageRef}>
      <figure className="artboard-figure" style={size ? { width: size.width } : undefined}>
        <figcaption className="artboard-meta">
          {pending === null && (
            <Button
              variant="ghost"
              size="sm"
              icon
              className="artboard-replay"
              aria-label="Replay"
              aria-keyshortcuts="R"
              title="Replay"
              onClick={onReplay}
            >
              <ReplayIcon />
            </Button>
          )}
        </figcaption>
        <div
          className="artboard"
          data-background={background}
          data-pending={pending !== null}
          style={size ? { width: size.width, height: size.height } : undefined}
        >
          <canvas ref={canvasRef} className="artboard-ink" aria-label={`Handwriting: ${writing.text}`} role="img" />
          {pending !== null && size && (
            <div className="artboard-skeleton" aria-hidden="true" style={{ "--pitch": `${size.pitch}px` } as CSSProperties}>
              {size.lines.map((width, i) => (
                <span key={i} style={{ width }} />
              ))}
            </div>
          )}
        </div>
      </figure>
    </div>
  );
}
