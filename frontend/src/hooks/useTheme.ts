import { useCallback, useEffect, useLayoutEffect, useState } from "react";

type ThemePreference = "system" | "light" | "dark";
export type Theme = "light" | "dark";

/** Read before first paint by the inline script in index.html; keep the key in sync. */
const STORAGE_KEY = "scriptify.theme";
const DARK_QUERY = "(prefers-color-scheme: dark)";

function readPreference(): ThemePreference {
  try {
    const value = localStorage.getItem(STORAGE_KEY);
    return value === "light" || value === "dark" ? value : "system";
  } catch {
    return "system";
  }
}

/**
 * The theme in use and a switch to the other one. The page follows the system
 * until the visitor picks the opposite; picking the system's theme again goes
 * back to following it. A choice is written to `data-theme` on the root
 * element, which the colour tokens key off.
 */
export function useTheme() {
  const [preference, setPreference] = useState<ThemePreference>(readPreference);
  const [systemDark, setSystemDark] = useState(() => window.matchMedia(DARK_QUERY).matches);

  useEffect(() => {
    const media = window.matchMedia(DARK_QUERY);
    const onChange = () => setSystemDark(media.matches);
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);

  const system: Theme = systemDark ? "dark" : "light";
  const theme: Theme = preference === "system" ? system : preference;

  useLayoutEffect(() => {
    const root = document.documentElement;
    if (preference === "system") root.removeAttribute("data-theme");
    else root.dataset.theme = preference;
    try {
      if (preference === "system") localStorage.removeItem(STORAGE_KEY);
      else localStorage.setItem(STORAGE_KEY, preference);
    } catch {
      // Not remembered across visits; the choice still applies now.
    }
    const page = getComputedStyle(root).getPropertyValue("--bg").trim();
    document.querySelectorAll('meta[name="theme-color"]').forEach((meta) => meta.setAttribute("content", page));
  }, [preference, theme]);

  const toggle = useCallback(() => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    setPreference(next === system ? "system" : next);
  }, [theme, system]);

  return { theme, toggle };
}
