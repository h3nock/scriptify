import { useCallback, useEffect, useRef, useState } from "react";
import Artboard from "./components/Artboard/Artboard";
import Composer from "./components/Composer/Composer";
import Inspector from "./components/Inspector/Inspector";
import { Segmented } from "./components/ui/controls";
import {
  GitHubIcon,
  Mark,
  MoonIcon,
  SunIcon,
  SystemIcon,
} from "./components/ui/icons";
import {
  useGeneration,
  useIsSlow,
  type GenerationRequest,
} from "./hooks/useGeneration";
import {
  INKS,
  NATURAL_MS_PER_POINT,
  PEN_WIDTHS,
  useSettings,
  wetInk,
} from "./hooks/useSettings";
import { useTheme, type ThemePreference } from "./hooks/useTheme";
import { MAX_CHARS } from "./ink/alphabet";
import type { HandwritingLayout, RawStrokes } from "./ink/handwriting";
import {
  downloadBlob,
  fileStem,
  handwritingPng,
  handwritingSvg,
} from "./ink/export";
import { checkServerHealth } from "./services/api";
import { DEFAULT_WRITING, type Writing } from "./writing";
import "./App.css";

/** A warm server answers in about a second; only a longer wait gets a waiting state. */
const SLOW_AFTER_MS = 1500;

export default function App() {
  const { settings, update } = useSettings();
  const { preference, setPreference, theme } = useTheme();
  const [writing, setWriting] = useState<Writing>(DEFAULT_WRITING);
  const [text, setText] = useState(DEFAULT_WRITING.text);
  const composerInput = useRef<HTMLInputElement>(null);
  // Bumping this writes the current line again from its first stroke.
  const [playToken, setPlayToken] = useState(0);
  const shownLayout = useRef<{ layout: HandwritingLayout; nib: number } | null>(
    null,
  );

  const onWritten = useCallback(
    (request: GenerationRequest, strokes: RawStrokes) => {
      setWriting({ text: request.text, bias: request.bias, strokes });
      setPlayToken((n) => n + 1);
    },
    [],
  );
  const {
    state: generation,
    generate: request,
    cancel,
  } = useGeneration(onWritten);
  const waiting = generation.status === "waiting";
  const slow = useIsSlow(waiting ? generation.startedAt : null, SLOW_AFTER_MS);
  // The placeholder only appears for a slow line; a quick one replaces the old writing directly.
  const pending = waiting && slow ? generation.request.text : null;

  const generate = useCallback(() => {
    const line = text.trim();
    if (line) request({ text: line, bias: settings.neatness });
  }, [text, settings.neatness, request]);

  const retry = useCallback(() => {
    if (generation.status === "failed") request(generation.request);
  }, [generation, request]);

  const replay = useCallback(() => setPlayToken((n) => n + 1), []);

  useEffect(() => {
    // The example writes itself on load, so the page opens showing what it does.
    replay();
    // A free hosted server sleeps when idle; asking after its health wakes it
    // while the visitor is still typing.
    void checkServerHealth();
  }, [replay]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const typing =
        event.target instanceof HTMLInputElement &&
        event.target.type !== "range";
      if (event.key === "Escape" && waiting) cancel();
      else if (
        !typing &&
        !event.metaKey &&
        !event.ctrlKey &&
        !event.altKey &&
        event.key.toLowerCase() === "r"
      )
        replay();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [waiting, cancel, replay]);

  const onLayout = useCallback((layout: HandwritingLayout, nib: number) => {
    shownLayout.current = { layout, nib };
  }, []);

  const download = useCallback(
    async (format: "png" | "svg") => {
      const shown = shownLayout.current;
      if (!shown) return;
      // On paper the download matches the artboard in the current theme. A
      // transparent one always takes the light-paper ink, so it reads when placed
      // on an ordinary white page even if it was saved from the dark theme.
      const onPaper = settings.background === "paper";
      const ink = INKS[settings.ink][onPaper ? theme : "light"];
      const paper = onPaper
        ? getComputedStyle(document.documentElement)
            .getPropertyValue("--artboard")
            .trim()
        : null;
      const name = fileStem(writing.text);
      if (format === "svg") {
        const svg = handwritingSvg(shown.layout, shown.nib, ink, paper);
        downloadBlob(new Blob([svg], { type: "image/svg+xml" }), `${name}.svg`);
      } else {
        downloadBlob(
          await handwritingPng(shown.layout, shown.nib, ink, paper),
          `${name}.png`,
        );
      }
    },
    [writing.text, settings.ink, settings.background, theme],
  );

  const ink = INKS[settings.ink][theme];

  return (
    <div className="app">
      <div className="frame">
        <span className="frame-cross frame-cross-tl" aria-hidden="true" />
        <span className="frame-cross frame-cross-tr" aria-hidden="true" />
        <header className="topbar">
          <a className="brand" href="/" aria-label="Scriptify home">
            <Mark />
            <span>Scriptify</span>
          </a>
          <div className="topbar-end">
            <Segmented<ThemePreference>
              label="Theme"
              size="sm"
              value={preference}
              onChange={setPreference}
              options={[
                {
                  value: "system",
                  label: <SystemIcon />,
                  name: "System theme",
                },
                { value: "light", label: <SunIcon />, name: "Light theme" },
                { value: "dark", label: <MoonIcon />, name: "Dark theme" },
              ]}
            />
            <a
              className="btn btn-ghost btn-md btn-icon"
              href="https://github.com/h3nock/scriptify"
              target="_blank"
              rel="noreferrer"
              aria-label="Source on GitHub"
              title="Source on GitHub"
            >
              <GitHubIcon />
            </a>
          </div>
        </header>

        <main className="workspace">
          <div className="workbench">
            <Artboard
              writing={writing}
              pending={pending}
              nibRatio={PEN_WIDTHS[settings.pen].ratio}
              ink={ink}
              wet={wetInk(ink, theme)}
              msPerPoint={NATURAL_MS_PER_POINT / settings.speed}
              background={settings.background}
              playToken={playToken}
              onReplay={replay}
              onLayout={onLayout}
            />
            <div className="composer-dock">
              <Composer
                inputRef={composerInput}
                text={text}
                onTextChange={setText}
                generation={generation}
                slow={slow}
                onGenerate={generate}
                onRetry={retry}
                onCancel={cancel}
              />
            </div>
          </div>
          <Inspector
            settings={settings}
            theme={theme}
            onSetting={update}
            shownNeatness={writing.bias}
            onDownload={download}
            downloadDisabled={pending !== null}
          />
        </main>
        <footer className="frame-note">
          <p>
            I’m hosting this demo on a small, shared server with a single vCPU,
            so generation can be slow. Lines are limited to {MAX_CHARS}{" "}
            characters for the same reason.
          </p>
        </footer>
        <span className="frame-cross frame-cross-bl" aria-hidden="true" />
        <span className="frame-cross frame-cross-br" aria-hidden="true" />
      </div>
    </div>
  );
}
