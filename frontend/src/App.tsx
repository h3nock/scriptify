import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Composer from "./components/Composer/Composer";
import Stage, { type Performance } from "./components/Stage/Stage";
import { GitHubIcon, Mark, MoonIcon, SunIcon } from "./components/ui/icons";
import { Tooltips } from "./components/ui/Tooltips";
import { useAppHeight } from "./hooks/useAppHeight";
import { useElementSize } from "./hooks/useElementSize";
import { useGeneration, useIsSlow, type GenerationRequest } from "./hooks/useGeneration";
import { exportColors, INKS, PAPER, PEN_WIDTHS, useSettings, type Settings } from "./hooks/useSettings";
import { useTheme } from "./hooks/useTheme";
import { unwritableCharacters } from "./ink/alphabet";
import { downloadBlob, fileStem, framePicture, handwritingPng, handwritingSvg } from "./ink/export";
import { layoutHandwriting, type RawStrokes } from "./ink/handwriting";
import { inkHandwriting } from "./ink/pen";
import type { InkColors } from "./ink/player";
import { checkServerHealth } from "./services/api";
import { DEFAULT_WRITING, type Writing } from "./writing";
import "./App.css";

/** Only a wait longer than this gets an explanation. */
const SLOW_AFTER_MS = 4000;
/** Lets someone step through the neatness samples without a request for each. */
const NEATNESS_SETTLE_MS = 300;

/** The share of the stage the writing may fill; narrow screens can't spare the margins. */
const fillWidth = (stage: number) => (stage < 700 ? 0.98 : 0.84);

/** Space between the writing and the card: the same whatever the writing, and a little tighter on short screens. */
const gapBelow = (stage: number) => Math.min(64, Math.max(28, stage * 0.18));

const takeKey = ({ text, neatness }: GenerationRequest) => `${neatness}:${text}`;

export default function App() {
  const { settings, update } = useSettings();
  const { theme, toggle } = useTheme();
  useAppHeight();
  const [text, setText] = useState("");
  const [writing, setWriting] = useState<Writing>(DEFAULT_WRITING);
  const [performance, setPerformance] = useState<Performance>({ fade: false });
  /** The last take of each line at each neatness, so going back to one shows the same writing. */
  const takes = useRef(new Map<string, RawStrokes>());

  const onWritten = useCallback((request: GenerationRequest, strokes: RawStrokes) => {
    takes.current.set(takeKey(request), strokes);
    setWriting({ text: request.text, strokes });
    setPerformance({ fade: false });
  }, []);
  const { state: generation, generate, cancel } = useGeneration(onWritten);
  const waiting = generation.status === "waiting";
  const slow = useIsSlow(waiting ? generation.startedAt : null, SLOW_AFTER_MS);

  const replay = useCallback(() => setPerformance({ fade: true }), []);

  const line = text.trim();
  const write = () => void generate({ text: line, neatness: settings.neatness });
  const retry = () => {
    if (generation.status === "failed") void generate(generation.request);
  };

  // Choosing a neatness writes the line again that way, so the choice shows its effect.
  const settle = useRef(0);
  useEffect(() => () => clearTimeout(settle.current), []);
  const rewrite = (neatness: Settings["neatness"]) => {
    const request = { text: line && unwritableCharacters(line).length === 0 ? line : writing.text, neatness };
    clearTimeout(settle.current);
    const take = takes.current.get(takeKey(request));
    if (take) {
      cancel();
      setWriting({ text: request.text, strokes: take });
      setPerformance({ fade: !waiting });
    } else {
      settle.current = window.setTimeout(() => void generate(request), NEATNESS_SETTLE_MS);
    }
  };

  const onSetting = <K extends keyof Settings>(key: K, value: Settings[K]) => {
    update(key, value);
    if (key === "neatness" && value !== settings.neatness) rewrite(value as Settings["neatness"]);
    if (key === "speed") replay();
  };

  useEffect(() => {
    // A free hosted server sleeps when idle; asking after its health wakes it
    // while the visitor is still typing.
    void checkServerHealth();
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && waiting) cancel();
      const typing = event.target instanceof HTMLInputElement;
      const modified = event.metaKey || event.ctrlKey || event.altKey;
      if (event.key.toLowerCase() === "r" && !typing && !modified) replay();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [waiting, cancel, replay]);

  const stage = useRef<HTMLElement>(null);
  const size = useElementSize(stage);
  const layout = useMemo(
    () =>
      size &&
      layoutHandwriting(writing.strokes, size.width * fillWidth(size.width), size.height - gapBelow(size.height)),
    [writing, size],
  );
  const strokes = useMemo(() => layout && inkHandwriting(layout, PEN_WIDTHS[settings.pen].ratio), [layout, settings.pen]);
  const picture = useMemo(() => layout && strokes && framePicture(layout, strokes), [layout, strokes]);

  const ink = INKS[settings.ink][theme];
  const colors = useMemo<InkColors>(
    // On white paper, wet ink is simply full strength; on dark it catches the light.
    () => ({ ink, paper: PAPER[theme], sheen: theme === "dark" ? [255, 255, 255] : ink }),
    [ink, theme],
  );

  const download = async (format: "png" | "svg") => {
    if (!picture) return;
    const { ink, paper, background } = exportColors(settings, theme);
    const blob =
      format === "svg"
        ? new Blob([handwritingSvg(picture, ink, paper, background)], { type: "image/svg+xml" })
        : await handwritingPng(picture, ink, paper, background);
    downloadBlob(blob, `${fileStem(writing.text)}.${format}`);
  };

  const themeLabel = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";

  return (
    <div className="app">
      <header>
        <h1 className="visually-hidden">Scriptify: text to handwriting</h1>
        <a className="brand" href="/" aria-label="Scriptify home">
          <Mark />
          <span>Scriptify</span>
        </a>
        <div className="header-end">
          <a
            className="icon-button"
            href="https://github.com/h3nock/scriptify"
            target="_blank"
            rel="noreferrer"
            aria-label="Source on GitHub"
            data-tip="Source on GitHub"
          >
            <GitHubIcon />
          </a>
          <button type="button" className="icon-button" aria-label={themeLabel} data-tip={theme === "dark" ? "Light theme" : "Dark theme"} onClick={toggle}>
            {theme === "dark" ? <SunIcon /> : <MoonIcon />}
          </button>
        </div>
      </header>

      <main ref={stage}>
        {size && layout && strokes && (
          <Stage
            text={writing.text}
            size={size}
            middle={size.height - gapBelow(size.height) - layout.bounds.height / 2}
            strokes={strokes}
            colors={colors}
            speed={settings.speed}
            performance={performance}
            waiting={waiting}
          />
        )}
      </main>

      <footer>
        <Composer
          text={text}
          onTextChange={setText}
          settings={settings}
          onSetting={onSetting}
          theme={theme}
          generation={generation}
          slow={slow}
          onWrite={write}
          onRetry={retry}
          onCancel={cancel}
          onReplay={replay}
          picture={picture}
          onDownload={download}
        />
      </footer>
      <Tooltips />
    </div>
  );
}
