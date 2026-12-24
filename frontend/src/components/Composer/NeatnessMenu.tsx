import { useMemo, type ReactNode } from "react";
import { INKS, NEATNESS, PAPER, PEN_WIDTHS, type Neatness, type Settings } from "../../hooks/useSettings";
import type { Theme } from "../../hooks/useTheme";
import { framePicture, type Picture } from "../../ink/export";
import { layoutHandwriting } from "../../ink/handwriting";
import { inkHandwriting } from "../../ink/pen";
import { Handwriting } from "../ui/Handwriting";
import { ChevronIcon } from "../ui/icons";
import { Popover } from "../ui/Popover";
import { Radios } from "../ui/Radios";

const LEVELS = Object.keys(NEATNESS) as Neatness[];

/** Box the samples are laid out in, in px; they scale to fit where they're shown. */
const SAMPLE_SIZE = 240;

/** Small writing needs a heavier nib to look like the same pen. */
const PANEL_WEIGHT = 1.5;
const BUTTON_WEIGHT = 2.4;

function pictures(nibRatio: number): Record<Neatness, Picture> {
  const drawn = LEVELS.map((level) => {
    const layout = layoutHandwriting(NEATNESS[level].sample, SAMPLE_SIZE, SAMPLE_SIZE)!;
    return framePicture(layout, inkHandwriting(layout, nibRatio));
  });
  // One frame for all three, so they show at the same scale. Layouts are centred on 0,0.
  const width = Math.max(...drawn.map((d) => d.bounds.width));
  const height = Math.max(...drawn.map((d) => d.bounds.height));
  const bounds = { x: -width / 2, y: -height / 2, width, height };
  return Object.fromEntries(LEVELS.map((level, i) => [level, { ...drawn[i], bounds }])) as Record<Neatness, Picture>;
}

interface NeatnessMenuProps {
  settings: Settings;
  theme: Theme;
  onChange: (neatness: Neatness) => void;
  /** Extra pen controls for the foot of the panel. */
  children: ReactNode;
}

/** Neatness as three real samples from the model, in the current ink and pen. */
export default function NeatnessMenu({ settings, theme, onChange, children }: NeatnessMenuProps) {
  const { ratio } = PEN_WIDTHS[settings.pen];
  const samples = useMemo(() => pictures(ratio * PANEL_WEIGHT), [ratio]);
  const buttons = useMemo(() => pictures(ratio * BUTTON_WEIGHT), [ratio]);
  const draw = (picture: Picture) => (
    <Handwriting picture={picture} ink={INKS[settings.ink][theme]} paper={PAPER[theme]} />
  );

  return (
    <Popover
      label={`Neatness: ${NEATNESS[settings.neatness].label}`}
      tip="Neatness"
      className="neatness"
      trigger={
        <>
          {draw(buttons[settings.neatness])}
          <ChevronIcon />
        </>
      }
    >
      <Radios<Neatness>
        label="Neatness"
        className="samples"
        options={LEVELS}
        value={settings.neatness}
        nameOf={(level) => NEATNESS[level].label}
        onChange={onChange}
      >
        {(level) => (
          <>
            {draw(samples[level])}
            <span>{NEATNESS[level].label}</span>
          </>
        )}
      </Radios>
      {children}
    </Popover>
  );
}
