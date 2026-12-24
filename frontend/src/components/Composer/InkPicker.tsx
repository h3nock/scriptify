import { useState, type KeyboardEvent, type PointerEvent } from "react";
import { inkColor, PAPER, type Settings } from "../../hooks/useSettings";
import type { Theme } from "../../hooks/useTheme";
import { hsvToRgb, isFaint, parseHex, rgbToHsv, toHex, type HSV } from "../../ink/color";
import { css } from "../../ink/pen";
import { Popover } from "../ui/Popover";

const clamp = (value: number) => Math.min(1, Math.max(0, value));

interface PickerProps {
  color: string;
  theme: Theme;
  onChange: (color: string) => void;
}

function Picker({ color, theme, onChange }: PickerProps) {
  // Kept as hue, saturation and value: a grey has no hue in RGB, and the hue slider mustn't jump when passing one.
  const [hsv, setHsv] = useState<HSV>(() => rgbToHsv(parseHex(color)!));
  const [typed, setTyped] = useState(color);

  const pick = (next: HSV) => {
    const hex = toHex(hsvToRgb(next));
    setHsv(next);
    setTyped(hex);
    onChange(hex);
  };

  const type = (text: string) => {
    setTyped(text);
    const rgb = parseHex(text);
    if (!rgb) return;
    setHsv(rgbToHsv(rgb));
    onChange(toHex(rgb));
  };

  const drag = (event: PointerEvent<HTMLDivElement>) => {
    if (event.type === "pointerdown") event.currentTarget.setPointerCapture(event.pointerId);
    else if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    const box = event.currentTarget.getBoundingClientRect();
    pick({
      ...hsv,
      s: clamp((event.clientX - box.left) / box.width),
      v: clamp(1 - (event.clientY - box.top) / box.height),
    });
  };

  const nudge = (event: KeyboardEvent) => {
    const step = event.shiftKey ? 0.1 : 0.02;
    const [ds, dv] =
      { ArrowRight: [step, 0], ArrowLeft: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[event.key] ?? [];
    if (ds === undefined || dv === undefined) return;
    event.preventDefault();
    pick({ ...hsv, s: clamp(hsv.s + ds), v: clamp(hsv.v + dv) });
  };

  const rgb = hsvToRgb(hsv);
  const faint = isFaint(rgb, PAPER[theme]);
  return (
    <>
      <div
        className="shade"
        role="slider"
        tabIndex={0}
        aria-label="Shade"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(hsv.v * 100)}
        aria-valuetext={`Saturation ${Math.round(hsv.s * 100)}%, brightness ${Math.round(hsv.v * 100)}%`}
        style={{ backgroundColor: css(hsvToRgb({ h: hsv.h, s: 1, v: 1 })) }}
        onPointerDown={drag}
        onPointerMove={drag}
        onKeyDown={nudge}
      >
        <i style={{ left: `${hsv.s * 100}%`, top: `${(1 - hsv.v) * 100}%`, backgroundColor: css(rgb) }} />
      </div>
      <input
        className="hue"
        type="range"
        aria-label="Hue"
        min={0}
        max={359}
        value={Math.round(hsv.h) % 360}
        onChange={(e) => pick({ ...hsv, h: Number(e.target.value) })}
      />
      <input
        className="hex"
        aria-label="Color code"
        aria-invalid={parseHex(typed) === null}
        value={typed}
        maxLength={7}
        autoComplete="off"
        spellCheck={false}
        onChange={(e) => type(e.target.value)}
        onBlur={() => setTyped(toHex(rgb))}
        onKeyDown={(e) => {
          // Enter would otherwise send the line to be written.
          if (e.key === "Enter") e.preventDefault();
        }}
      />
      {faint && <p className="hint">Hard to see on this {theme} page.</p>}
    </>
  );
}

interface InkPickerProps {
  settings: Settings;
  theme: Theme;
  onColor: (color: string) => void;
}

/** The last ink swatch: any colour at all, used exactly as picked. */
export default function InkPicker({ settings, theme, onColor }: InkPickerProps) {
  const chosen = settings.ink === "custom";
  const color = toHex(inkColor(settings, theme));
  return (
    <Popover
      label={chosen ? `Custom ink, ${color}` : "Custom ink"}
      tip="Any color"
      className="ink-picker"
      // Goes back to the visitor's own colour, or starts from the ink in use, so the writing never changes by surprise.
      onOpen={() => onColor(settings.customInk ?? color)}
      trigger={
        <i className={chosen ? "chosen" : "rainbow"} style={chosen ? { background: color } : undefined} />
      }
    >
      <Picker color={color} theme={theme} onChange={onColor} />
    </Popover>
  );
}
