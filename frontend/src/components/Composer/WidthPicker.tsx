import { penRatio, WIDTH_RANGE, type Settings } from "../../hooks/useSettings";
import { AdjustIcon } from "../ui/icons";
import { Popover } from "../ui/Popover";

const STEPS = 100;
const span = Math.log(WIDTH_RANGE.max / WIDTH_RANGE.min);

/** The slider moves in even ratios, so a small nudge looks like the same change at either end. */
const toStep = (ratio: number) => Math.round((Math.log(ratio / WIDTH_RANGE.min) / span) * STEPS);
const toRatio = (step: number) => WIDTH_RANGE.min * Math.exp((step / STEPS) * span);

/** Height of the bar that stands for a width, in px; matches the presets' bars. */
const barHeight = (ratio: number) => Math.min(14, Math.max(1, Math.round(ratio * 125)));

interface WidthSliderProps {
  settings: Settings;
  onWidth: (ratio: number) => void;
}

export function WidthSlider({ settings, onWidth }: WidthSliderProps) {
  const step = toStep(penRatio(settings));
  return (
    <div className="width-slider">
      <i />
      <input
        type="range"
        aria-label="Pen width"
        min={0}
        max={STEPS}
        value={step}
        onChange={(e) => onWidth(toRatio(Number(e.target.value)))}
      />
    </div>
  );
}

/** The last pen width: any width at all. The writing on the page shows the result. */
export default function WidthPicker({ settings, onWidth }: WidthSliderProps) {
  const chosen = settings.pen === "custom";
  return (
    <Popover
      label="Custom pen width"
      tip="Any width"
      className="width-picker nibs-inline"
      onOpen={() => onWidth(settings.customWidth ?? penRatio(settings))}
      trigger={chosen ? <i className="chosen" style={{ height: barHeight(penRatio(settings)) }} /> : <AdjustIcon />}
    >
      <WidthSlider settings={settings} onWidth={onWidth} />
    </Popover>
  );
}
