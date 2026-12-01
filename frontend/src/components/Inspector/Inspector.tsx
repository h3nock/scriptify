import { useId, type ReactNode } from "react";
import {
  INKS,
  NEATNESS,
  PEN_WIDTHS,
  type InkName,
  type PenWidth,
  type Settings,
  type Speed,
} from "../../hooks/useSettings";
import type { Theme } from "../../hooks/useTheme";
import { Button, Segmented, Slider } from "../ui/controls";
import { DownloadIcon } from "../ui/icons";
import "./Inspector.css";

interface InspectorProps {
  settings: Settings;
  theme: Theme;
  onSetting: <K extends keyof Settings>(key: K, value: Settings[K]) => void;
  /** Neatness the writing on the artboard was made with. */
  shownNeatness: number;
  onDownload: (format: "png" | "svg") => void;
  /** Nothing to download while the artboard is waiting for a new take. */
  downloadDisabled: boolean;
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="inspector-section" aria-label={title}>
      <h2 className="inspector-section-head">{title}</h2>
      {children}
    </section>
  );
}

function neatnessWord(value: number) {
  if (value < 1.2) return "Loose";
  if (value < 3) return "Balanced";
  return "Neat";
}

function Field({
  label,
  htmlFor,
  children,
  value,
}: {
  label: string;
  htmlFor?: string;
  children: ReactNode;
  value?: ReactNode;
}) {
  return (
    <div className="field">
      <div className="field-head">
        {htmlFor ? (
          <label htmlFor={htmlFor}>{label}</label>
        ) : (
          <span>{label}</span>
        )}
        {value !== undefined && <span className="field-value">{value}</span>}
      </div>
      {children}
    </div>
  );
}

export default function Inspector(props: InspectorProps) {
  const {
    settings,
    theme,
    onSetting,
    shownNeatness,
    onDownload,
    downloadDisabled,
  } = props;
  const neatnessId = useId();
  const word = neatnessWord(settings.neatness);
  return (
    <aside className="inspector" aria-label="Settings">
      <Section title="Handwriting">
        <Field
          label="Neatness"
          htmlFor={neatnessId}
          value={`${word} ${settings.neatness.toFixed(1)}`}
        >
          <Slider
            id={neatnessId}
            {...NEATNESS}
            value={settings.neatness}
            valueText={`${word}, ${settings.neatness.toFixed(1)}`}
            onChange={(v) => onSetting("neatness", v)}
          />
          <div className="scale-labels" aria-hidden="true">
            <span>Loose</span>
            <span>Neat</span>
          </div>
          {Math.abs(settings.neatness - shownNeatness) > 0.05 && (
            <p className="hint">Applies the next time you generate.</p>
          )}
        </Field>
      </Section>

      <Section title="Pen">
        <Field label="Width">
          <Segmented<PenWidth>
            label="Pen width"
            value={settings.pen}
            onChange={(v) => onSetting("pen", v)}
            options={(Object.keys(PEN_WIDTHS) as PenWidth[]).map((key) => ({
              value: key,
              label: PEN_WIDTHS[key].label,
            }))}
          />
        </Field>
        <Field label="Ink" value={INKS[settings.ink].label}>
          <div className="swatches" role="radiogroup" aria-label="Ink colour">
            {(Object.keys(INKS) as InkName[]).map((key) => (
              <button
                key={key}
                type="button"
                role="radio"
                className="swatch"
                aria-checked={settings.ink === key}
                aria-label={INKS[key].label}
                title={INKS[key].label}
                style={{ color: `rgb(${INKS[key][theme].join(",")})` }}
                onClick={() => onSetting("ink", key)}
              />
            ))}
          </div>
        </Field>
        <Field label="Speed">
          <Segmented<Speed>
            label="Playback speed"
            value={settings.speed}
            onChange={(v) => onSetting("speed", v)}
            options={[
              { value: 0.5, label: "0.5×" },
              { value: 1, label: "1×" },
              { value: 2, label: "2×" },
            ]}
          />
        </Field>
      </Section>

      <Section title="Export">
        <Field label="Background">
          <Segmented
            label="Export background"
            value={settings.background}
            onChange={(v) => onSetting("background", v)}
            options={[
              { value: "transparent", label: "Transparent" },
              { value: "paper", label: "Paper" },
            ]}
          />
        </Field>
        <p className="hint">
          {settings.background === "paper"
            ? `${theme === "light" ? "White" : "Dark"} background, as shown.`
            : theme === "light"
              ? "No background, for light pages."
              : "No background. Ink downloads dark so it reads on light pages."}
        </p>
        <div className="export-actions">
          <Button onClick={() => onDownload("png")} disabled={downloadDisabled}>
            <DownloadIcon /> PNG
          </Button>
          <Button onClick={() => onDownload("svg")} disabled={downloadDisabled}>
            <DownloadIcon /> SVG
          </Button>
        </div>
      </Section>
    </aside>
  );
}
