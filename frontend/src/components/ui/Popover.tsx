import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";

interface PopoverProps {
  /** Names the button and the panel it opens. */
  label: string;
  /** The label shown on hover. */
  tip: string;
  className: string;
  onOpen?: () => void;
  trigger: ReactNode;
  children: ReactNode;
}

/** A button that opens a small panel above it. Escape, or a press anywhere else, closes it. */
export function Popover({ label, tip, className, onOpen, trigger, children }: PopoverProps) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const panelId = useId();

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
        onClick={() => {
          if (!open) onOpen?.();
          setOpen(!open);
        }}
      >
        {trigger}
      </button>
      {open && (
        <div id={panelId} className="popover-panel" role="group" aria-label={label}>
          {children}
        </div>
      )}
    </div>
  );
}
