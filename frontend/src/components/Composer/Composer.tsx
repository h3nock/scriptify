import { useEffect, useId, type FormEvent, type RefObject } from "react";
import {
  MAX_CHARS,
  normalizeLine,
  unwritableCharacters,
} from "../../ink/alphabet";
import {
  useElapsedSeconds,
  type GenerationState,
} from "../../hooks/useGeneration";
import { Button, Kbd, Spinner } from "../ui/controls";
import { AlertIcon } from "../ui/icons";
import "./Composer.css";

interface ComposerProps {
  inputRef: RefObject<HTMLInputElement | null>;
  text: string;
  onTextChange: (text: string) => void;
  generation: GenerationState;
  /** The wait has gone on long enough to show Cancel and a status line. */
  slow: boolean;
  onGenerate: () => void;
  /** Sends the failed request again, whatever the field holds now. */
  onRetry: () => void;
  onCancel: () => void;
}

function Waiting({ startedAt }: { startedAt: number }) {
  const seconds = useElapsedSeconds(startedAt);
  return (
    <p className="composer-status-line" role="status">
      <Spinner />
      <span>
        <span className="composer-status-main">Generating</span>{" "}
        <span className="composer-status-time">{seconds}s</span>
        {seconds >= 60 ? (
          <span className="composer-status-note">
            Still working. A server that was asleep takes longer to wake.
          </span>
        ) : seconds >= 8 ? (
          <span className="composer-status-note">
            The server may have been asleep. Waking it takes up to a minute.
          </span>
        ) : null}
      </span>
    </p>
  );
}

/** The line to write, and the action that writes it. */
export default function Composer(props: ComposerProps) {
  const {
    inputRef,
    text,
    onTextChange,
    generation,
    slow,
    onGenerate,
    onRetry,
    onCancel,
  } = props;
  const ids = { input: useId(), status: useId() };
  const waiting = generation.status === "waiting";
  const unwritable = unwritableCharacters(text);
  const canGenerate =
    text.trim().length > 0 && unwritable.length === 0 && !waiting;

  // With a mouse and keyboard the page opens ready to type. Touch screens skip
  // this: an on-screen keyboard would cover the example as it writes itself.
  useEffect(() => {
    if (!matchMedia("(pointer: fine)").matches) return;
    inputRef.current?.focus({ preventScroll: true });
    inputRef.current?.select();
  }, [inputRef]);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (canGenerate) onGenerate();
  };

  return (
    <div className="composer">
      <form
        className="composer-box"
        data-invalid={unwritable.length > 0}
        onSubmit={submit}
      >
        <div className="composer-line">
          <input
            ref={inputRef}
            id={ids.input}
            className="composer-input"
            aria-label="Text to write"
            value={text}
            maxLength={MAX_CHARS}
            placeholder="Type a line to write"
            autoComplete="off"
            spellCheck={false}
            enterKeyHint="go"
            readOnly={waiting}
            aria-busy={waiting}
            aria-describedby={ids.status}
            onChange={(e) => onTextChange(normalizeLine(e.target.value))}
          />
          <span className="composer-count" aria-hidden="true">
            {text.length}/{MAX_CHARS}
          </span>
          {waiting && slow ? (
            <Button className="composer-action" onClick={onCancel}>
              Cancel <Kbd>Esc</Kbd>
            </Button>
          ) : (
            // While a quick answer is on its way the button keeps its place and
            // look, with a spinner where the key hint was.
            <Button
              type="submit"
              variant="primary"
              className="composer-action"
              disabled={!waiting && !canGenerate}
              aria-busy={waiting}
            >
              Generate {waiting ? <Spinner /> : <Kbd>↵</Kbd>}
            </Button>
          )}
        </div>
      </form>

      <div className="composer-status" id={ids.status}>
        {unwritable.length > 0 ? (
          <p className="composer-status-line composer-status-danger">
            <AlertIcon />
            <span>
              The pen can’t write {unwritable.map((c) => `“${c}”`).join(", ")}.
              Use letters, digits and basic punctuation.
            </span>
          </p>
        ) : generation.status === "waiting" && slow ? (
          <Waiting startedAt={generation.startedAt} />
        ) : generation.status === "failed" ? (
          <p
            className="composer-status-line composer-status-danger"
            role="alert"
          >
            <AlertIcon />
            <span>
              {generation.message}{" "}
              <Button
                variant="ghost"
                size="sm"
                className="composer-retry"
                onClick={onRetry}
              >
                Try again
              </Button>
            </span>
          </p>
        ) : null}
      </div>
    </div>
  );
}
