import { useLayoutEffect } from "react";

/**
 * Keeps `--app-height` at the height that is really visible. An on-screen
 * keyboard covers the page without resizing it on iPhones, so without this the
 * writing and the field would be laid out behind the keys.
 */
export function useAppHeight() {
  useLayoutEffect(() => {
    const viewport = window.visualViewport;
    if (!viewport) return;
    const update = () => {
      // Pinching to zoom also shrinks the visible part; the layout shouldn't follow that.
      if (viewport.scale > 1.01) return;
      document.documentElement.style.setProperty("--app-height", `${Math.round(viewport.height)}px`);
    };
    update();
    viewport.addEventListener("resize", update);
    return () => viewport.removeEventListener("resize", update);
  }, []);
}
