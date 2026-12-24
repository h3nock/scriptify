import { useEffect, useState } from "react";
import { exportColors, type Background, type Settings } from "../../hooks/useSettings";
import type { Theme } from "../../hooks/useTheme";
import type { Picture } from "../../ink/export";
import { css } from "../../ink/pen";
import { Handwriting } from "../ui/Handwriting";
import { CheckIcon, DownloadIcon } from "../ui/icons";
import { Popover } from "../ui/Popover";
import { Radios } from "../ui/Radios";

const BACKGROUNDS: Record<Background, string> = { transparent: "Transparent", paper: "Paper" };
const FORMATS = ["png", "svg"] as const;
type Format = (typeof FORMATS)[number];

/** How long a button says its file was saved. */
const SAVED_MS = 1800;

interface DownloadMenuProps {
  picture: Picture | null;
  settings: Settings;
  theme: Theme;
  onBackground: (background: Background) => void;
  onDownload: (format: Format) => Promise<void>;
}

function Panel({ picture, settings, theme, onBackground, onDownload }: DownloadMenuProps) {
  const [saved, setSaved] = useState<Format | null>(null);
  useEffect(() => {
    if (!saved) return;
    const timer = setTimeout(() => setSaved(null), SAVED_MS);
    return () => clearTimeout(timer);
  }, [saved]);

  const { ink, paper, background } = exportColors(settings, theme);
  return (
    <>
      <div
        className="preview"
        data-transparent={background === null}
        style={{ backgroundColor: css(background ?? paper) }}
      >
        {picture && <Handwriting picture={picture} ink={ink} paper={paper} />}
      </div>
      <Radios<Background>
        label="Background"
        className="segmented"
        options={Object.keys(BACKGROUNDS) as Background[]}
        value={settings.background}
        nameOf={(option) => BACKGROUNDS[option]}
        onChange={onBackground}
      >
        {(option) => BACKGROUNDS[option]}
      </Radios>
      <p className="hint">
        {background
          ? `${theme === "dark" ? "Dark" : "White"} background, as shown.`
          : theme === "dark"
            ? "No background. Ink downloads dark so it reads on light pages."
            : "No background, for light pages."}
      </p>
      <div className="formats">
        {FORMATS.map((format) => (
          <button
            key={format}
            type="button"
            disabled={!picture}
            onClick={() => void onDownload(format).then(() => setSaved(format))}
          >
            {saved === format ? <CheckIcon /> : null}
            {saved === format ? "Saved" : format.toUpperCase()}
          </button>
        ))}
      </div>
    </>
  );
}

/** Shows the file exactly as it will be saved, then saves it. */
export default function DownloadMenu(props: DownloadMenuProps) {
  return (
    <Popover label="Download" tip="Download" className="download" trigger={<DownloadIcon />}>
      <Panel {...props} />
    </Popover>
  );
}
