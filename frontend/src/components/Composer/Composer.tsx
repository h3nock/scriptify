import { useEffect, useId, useRef, type FormEvent, type ReactNode } from "react";
import { useElapsedSeconds, type GenerationState } from "../../hooks/useGeneration";
import { inkLabel, INKS, PEN_WIDTHS, SPEEDS, type InkName, type PenWidth, type Settings } from "../../hooks/useSettings";
import type { Theme } from "../../hooks/useTheme";
import { MAX_CHARS, normalizeLine, unwritableCharacters } from "../../ink/alphabet";
import type { Picture } from "../../ink/export";
import { css } from "../../ink/pen";
import { AlertIcon, ReplayIcon, WriteIcon } from "../ui/icons";
import { Radios } from "../ui/Radios";
import DownloadMenu from "./DownloadMenu";
import InkPicker from "./InkPicker";
import NeatnessMenu from "./NeatnessMenu";
import WidthPicker, { WidthSlider } from "./WidthPicker";
import "./Composer.css";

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

function Waiting({ startedAt }: { startedAt: number }) {
  const seconds = useElapsedSeconds(startedAt);
  return (
    <>
      <span>
        {seconds >= 60
          ? "The server is still waking up"
          : seconds >= 8
            ? "Waking the server can take a minute"
            : "Still writing"}
      </span>
      <span className="elapsed">{seconds}s</span>
    </>
  );
}

/** The line to write, the pen to write it with, and what to do with the result. */
export default function Composer(props: ComposerProps) {
  const { text, onTextChange, settings, onSetting, theme, generation, slow } = props;
  const { onWrite, onRetry, onCancel, onReplay, picture, onDownload } = props;
  const input = useRef<HTMLInputElement>(null);
  const statusId = useId();
  const noteId = useId();
  const waiting = generation.status === "waiting";
  const unwritable = unwritableCharacters(text);
  const canWrite = text.trim().length > 0 && unwritable.length === 0;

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
          <span className="phrase">The pen can’t write {unwritable.map((c) => `“${c}”`).join(", ")}.</span>{" "}
          <span className="phrase">Use letters, digits and basic punctuation.</span>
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
  } else if (generation.status === "waiting" && slow) {
    status = <Waiting startedAt={generation.startedAt} />;
  }

  const setWidth = (ratio: number) => {
    onSetting("customWidth", ratio);
    onSetting("pen", "custom");
  };
  const penWidths = (className: string) => (
    <Radios<PenWidth>
      label="Pen width"
      className={`nibs ${className}`.trim()}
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
            aria-describedby={`${statusId} ${noteId}`}
            aria-invalid={unwritable.length > 0}
            value={text}
            maxLength={MAX_CHARS}
            placeholder="Type something to write"
            autoComplete="off"
            spellCheck={false}
            enterKeyHint="go"
            onChange={(e) => onTextChange(normalizeLine(e.target.value))}
          />
          <span className="count" aria-hidden="true">
            {text.length}/{MAX_CHARS}
          </span>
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
          <InkPicker
            settings={settings}
            theme={theme}
            onColor={(color) => {
              onSetting("customInk", color);
              onSetting("ink", "custom");
            }}
          />
          <span className="rule" />
          {penWidths("nibs-inline")}
          <WidthPicker settings={settings} onWidth={setWidth} />
          <span className="rule nibs-inline" />
          <NeatnessMenu settings={settings} theme={theme} onChange={(neatness) => onSetting("neatness", neatness)}>
            <div className="nibs-panel">
              {penWidths("")}
              <WidthSlider settings={settings} onWidth={setWidth} />
            </div>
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

      <p className="note" id={noteId}>
        <span className="phrase">This demo runs on a small shared server, so it can be slow</span>{" "}
        <span className="phrase">and lines are limited to {MAX_CHARS} characters.</span>
      </p>
    </div>
  );
}
