import { useRef, type KeyboardEvent, type ReactNode } from "react";

interface RadiosProps<T extends string> {
  label: string;
  className: string;
  options: readonly T[];
  value: T;
  /** The option's name, for screen readers. */
  nameOf: (option: T) => string;
  /** The label shown on hover, for options that don't already show their name. */
  tipOf?: (option: T) => string;
  onChange: (option: T) => void;
  children: (option: T) => ReactNode;
}

/** A radio group whose options are drawn by `children`; arrow keys move the choice. */
export function Radios<T extends string>(props: RadiosProps<T>) {
  const { label, className, options, value, nameOf, tipOf, onChange, children } = props;
  const group = useRef<HTMLDivElement>(null);

  const onKeyDown = (event: KeyboardEvent) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const next = (options.indexOf(value) + step + options.length) % options.length;
    onChange(options[next]);
    group.current?.querySelectorAll<HTMLButtonElement>("[role=radio]")[next]?.focus();
  };

  return (
    <div ref={group} className={className} role="radiogroup" aria-label={label} onKeyDown={onKeyDown}>
      {options.map((option) => (
        <button
          key={option}
          type="button"
          role="radio"
          aria-checked={option === value}
          aria-label={nameOf(option)}
          data-tip={tipOf?.(option)}
          tabIndex={option === value ? 0 : -1}
          onClick={() => onChange(option)}
        >
          {children(option)}
        </button>
      ))}
    </div>
  );
}
