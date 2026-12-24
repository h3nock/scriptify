import { useEffect, useId, useRef, type FormEvent, type ReactNode } from "react";
import type { GenerationState } from "../../hooks/useGeneration";
import { inkLabel, INKS, PEN_WIDTHS, SPEEDS, type InkName, type PenWidth, type Settings } from "../../hooks/useSettings";
import type { Theme } from "../../hooks/useTheme";
import { MAX_CHARS, normalizeLine, unwritableCharacters } from "../../ink/alphabet";
import type { Picture } from "../../ink/export";
import { css } from "../../ink/pen";
import { AlertIcon, ReplayIcon, WriteIcon } from "../ui/icons";
import { Radios } from "../ui/Radios";
import DownloadMenu from "./DownloadMenu";
import NeatnessMenu from "./NeatnessMenu";
import "./Composer.css";

/** The character count stays out of the way until this many are left. */
const COUNT_FROM_REMAINING = 8;

interface ComposerProps {
  text: string;
  onTextChange: (text: string) => void;
  settings: Settings;
  onSetting: <K extends keyof Settings>(key: K, value: Settings[K]) => void;
  theme: Theme;
  generation: GenerationState;
  /** The wait has gone on long enough to explain. */
  slow: boolean;
  onWrite: () => void;
  onRetry: () => void;
  onCancel: () => void;
  onReplay: () => void;
  picture: Picture | null;
  onDownload: (format: "png" | "svg") => Promise<void>;
}

/** The line to write, the pen to write it with, and what to do with the result. */
export default function Composer(props: ComposerProps) {
  const { text, onTextChange, settings, onSetting, theme, generation, slow } = props;
  const { onWrite, onRetry, onCancel, onReplay, picture, onDownload } = props;
  const input = useRef<HTMLInputElement>(null);
  const statusId = useId();
  const waiting = generation.status === "waiting";
  const unwritable = unwritableCharacters(text);
  const canWrite = text.trim().length > 0 && unwritable.length === 0;
  const remaining = MAX_CHARS - text.length;

  // With a mouse and keyboard the page opens ready to type. Touch screens skip
  // this: an on-screen keyboard would cover the example as it writes itself.
  useEffect(() => {
    if (matchMedia("(pointer: fine)").matches) input.current?.focus({ preventScroll: true });
  }, []);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (canWrite) onWrite();
  };

  let status: ReactNode = null;
  if (unwritable.length > 0) {
    status = (
      <>
        <AlertIcon />
        <span>
          The pen can’t write {unwritable.map((c) => `“${c}”`).join(", ")}. Use letters, digits and basic punctuation.
        </span>
      </>
    );
  } else if (generation.status === "failed") {
    status = (
      <>
        <AlertIcon />
        <span>{generation.message}</span>
        <button type="button" className="status-action" onClick={onRetry}>
          Try again
        </button>
      </>
    );
  } else if (slow) {
    status = <span>Still writing. This runs on one small shared server, so waking it can take a minute.</span>;
  }

  const penWidths = (className: string) => (
    <Radios<PenWidth>
      label="Pen width"
      className={`nibs ${className}`}
      options={Object.keys(PEN_WIDTHS) as PenWidth[]}
      value={settings.pen}
      nameOf={(pen) => PEN_WIDTHS[pen].label}
      tipOf={(pen) => `${PEN_WIDTHS[pen].label} pen`}
      onChange={(pen) => onSetting("pen", pen)}
    >
      {(pen) => <i style={{ height: PEN_WIDTHS[pen].bar }} />}
    </Radios>
  );

  return (
    <div className="composer">
      <div className="status" id={statusId} role="status">
        {status && <p>{status}</p>}
      </div>

      <form className="card" onSubmit={submit} data-invalid={unwritable.length > 0}>
        <div className="line">
          <input
            ref={input}
            aria-label="Text to write"
            aria-describedby={statusId}
            aria-invalid={unwritable.length > 0}
            value={text}
            maxLength={MAX_CHARS}
            placeholder="Type something to write"
            autoComplete="off"
            spellCheck={false}
            enterKeyHint="go"
            onChange={(e) => onTextChange(normalizeLine(e.target.value))}
          />
          {remaining <= COUNT_FROM_REMAINING && (
            <span className="count">
              {remaining}
              <span className="visually-hidden"> characters left</span>
            </span>
          )}
          {waiting ? (
            <button type="button" className="write" data-waiting aria-label="Stop" data-tip="Stop" data-tip-key="Esc" data-tip-side="above" onClick={onCancel}>
              <i />
            </button>
          ) : (
            <button type="submit" className="write" aria-label="Write" data-tip="Write" data-tip-key="↵" data-tip-side="above" disabled={!canWrite}>
              <WriteIcon />
            </button>
          )}
        </div>

        <div className="tools">
          <Radios<InkName>
            label="Ink"
            className="inks"
            options={Object.keys(INKS) as InkName[]}
            value={settings.ink}
            nameOf={(ink) => inkLabel(ink, theme)}
            tipOf={(ink) => `${inkLabel(ink, theme)} ink`}
            onChange={(ink) => onSetting("ink", ink)}
          >
            {(ink) => <i style={{ background: css(INKS[ink][theme]) }} />}
          </Radios>
          <span className="rule" />
          {penWidths("nibs-inline")}
          <span className="rule nibs-inline" />
          <NeatnessMenu settings={settings} theme={theme} onChange={(neatness) => onSetting("neatness", neatness)}>
            {penWidths("nibs-panel")}
          </NeatnessMenu>
          <span className="spacer" />
          <button
            type="button"
            className="icon-button speed"
            aria-label={`Writing speed ${settings.speed}×`}
            data-tip="Writing speed"
            onClick={() => onSetting("speed", SPEEDS[(SPEEDS.indexOf(settings.speed) + 1) % SPEEDS.length])}
          >
            {settings.speed}×
          </button>
          <button
            type="button"
            className="icon-button"
            aria-label="Replay"
            aria-keyshortcuts="R"
            data-tip="Replay"
            data-tip-key="R"
            onClick={onReplay}
          >
            <ReplayIcon />
          </button>
          <DownloadMenu
            picture={picture}
            settings={settings}
            theme={theme}
            onBackground={(background) => onSetting("background", background)}
            onDownload={onDownload}
          />
        </div>
      </form>
    </div>
  );
}
