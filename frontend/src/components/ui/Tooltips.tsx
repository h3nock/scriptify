import { useEffect, useLayoutEffect, useRef, useState } from "react";
import "./Tooltips.css";

/** Long enough to ignore a pointer passing through, short enough to feel immediate. */
const SHOW_AFTER_MS = 80;
/** Moving to another control within this time shows its label with no wait at all. */
const WARM_MS = 400;
/** Space between a label and its control, and the least space to the window's edge. */
const GAP = 6;
const EDGE = 8;

interface Tip {
  target: HTMLElement;
  text: string;
  shortcut?: string;
  /** Follows straight on from another label, so it appears without a fade. */
  warm: boolean;
}

const tipTarget = (event: Event) =>
  event.target instanceof Element ? event.target.closest<HTMLElement>("[data-tip]") : null;

/**
 * Labels for controls that only show an icon. One listener serves the page:
 * give a control `data-tip`, `data-tip-key` if it has a shortcut, and
 * `data-tip-side="above"` if something sits right below it. The
 * control still needs its own `aria-label`; this layer is for the eyes only.
 * Touch has no hover, so it shows none.
 */
export function Tooltips() {
  const [tip, setTip] = useState<Tip | null>(null);
  const label = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let current: HTMLElement | null = null;
    let timer = 0;
    let shown = false;
    let hiddenAt = -Infinity;

    const hide = () => {
      clearTimeout(timer);
      if (shown) hiddenAt = performance.now();
      shown = false;
      setTip(null);
    };
    const enter = (target: HTMLElement | null) => {
      if (target === current) return;
      const warm = shown || performance.now() - hiddenAt < WARM_MS;
      hide();
      current = target;
      // An open panel already says what its button is for.
      if (!target || target.getAttribute("aria-expanded") === "true") return;
      const show = () => {
        shown = true;
        setTip({ target, text: target.dataset.tip!, shortcut: target.dataset.tipKey, warm });
      };
      if (warm) show();
      else timer = window.setTimeout(show, SHOW_AFTER_MS);
    };

    const onPointerOver = (event: PointerEvent) => {
      if (event.pointerType !== "touch") enter(tipTarget(event));
    };
    const onPointerLeave = () => enter(null);
    const onFocus = (event: FocusEvent) => {
      const target = tipTarget(event);
      if (target?.matches(":focus-visible")) enter(target);
    };
    const onBlur = (event: FocusEvent) => {
      if (tipTarget(event) === current) enter(null);
    };
    // Once pressed, a control has been understood; its label stays away until the pointer comes back.
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" || event.key === "Enter" || event.key === " ") hide();
    };

    const root = document.documentElement;
    document.addEventListener("pointerover", onPointerOver);
    root.addEventListener("pointerleave", onPointerLeave);
    document.addEventListener("focusin", onFocus);
    document.addEventListener("focusout", onBlur);
    document.addEventListener("pointerdown", hide);
    document.addEventListener("keydown", onKeyDown);
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    return () => {
      clearTimeout(timer);
      document.removeEventListener("pointerover", onPointerOver);
      root.removeEventListener("pointerleave", onPointerLeave);
      document.removeEventListener("focusin", onFocus);
      document.removeEventListener("focusout", onBlur);
      document.removeEventListener("pointerdown", hide);
      document.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("resize", hide);
    };
  }, []);

  // Centred below the control, where it covers nothing on the card, unless the
  // control asks for above or there's no room. Always kept inside the window.
  useLayoutEffect(() => {
    const element = label.current;
    if (!tip || !element) return;
    const box = tip.target.getBoundingClientRect();
    const { offsetWidth: width, offsetHeight: height } = element;
    const centred = box.left + (box.width - width) / 2;
    const left = Math.max(EDGE, Math.min(centred, document.documentElement.clientWidth - EDGE - width));
    const above = box.top - GAP - height;
    const below = box.bottom + GAP;
    const fitsBelow = below + height <= document.documentElement.clientHeight - 2;
    const top = above >= EDGE && (tip.target.dataset.tipSide === "above" || !fitsBelow) ? above : below;
    element.style.left = `${Math.round(left)}px`;
    element.style.top = `${Math.round(top)}px`;
  }, [tip]);

  if (!tip) return null;
  return (
    <div ref={label} className="tooltip" data-warm={tip.warm} aria-hidden="true">
      {tip.text}
      {tip.shortcut && <kbd>{tip.shortcut}</kbd>}
    </div>
  );
}
