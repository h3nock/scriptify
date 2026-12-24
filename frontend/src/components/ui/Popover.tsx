import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";

interface PopoverProps {
  /** Names the button and the panel it opens. */
  label: string;
  /** The label shown on hover. */
  tip: string;
  className: string;
  trigger: ReactNode;
  children: ReactNode;
}

/** Least space to leave around an open panel, in CSS pixels. */
const MARGIN = 8;

/** A button that opens a small panel below the card, or above it where only that has room. Escape, or a press anywhere else, closes it. */
export function Popover({ label, tip, className, trigger, children }: PopoverProps) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const panelId = useId();

  useLayoutEffect(() => {
    if (!open || !panel.current) return;
    const card = panel.current.offsetParent!.getBoundingClientRect();
    const needed = panel.current.offsetHeight + MARGIN * 2;
    const below = (window.visualViewport?.height ?? window.innerHeight) - card.bottom;
    panel.current.dataset.side = below >= needed || below >= card.top ? "below" : "above";
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onLeave = (event: Event) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", onLeave);
    document.addEventListener("focusin", onLeave);
    return () => {
      document.removeEventListener("pointerdown", onLeave);
      document.removeEventListener("focusin", onLeave);
    };
  }, [open]);

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "Escape" || !open) return;
    event.stopPropagation();
    setOpen(false);
    button.current?.focus();
  };

  return (
    <div ref={root} className={`popover ${className}`} onKeyDown={onKeyDown}>
      <button
        ref={button}
        type="button"
        className="icon-button"
        aria-label={label}
        data-tip={tip}
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        onClick={() => setOpen(!open)}
      >
        {trigger}
      </button>
      {open && (
        <div ref={panel} id={panelId} className="popover-panel" role="group" aria-label={label}>
          {children}
        </div>
      )}
    </div>
  );
}
