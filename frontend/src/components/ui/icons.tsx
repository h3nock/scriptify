import type { SVGProps } from "react";

/** Line icons on a 16-unit grid, drawn for this app. At 18px their lines are 1.5px and match the weight of the 16px GitHub mark. */
function Icon(props: SVGProps<SVGSVGElement>) {
  return (
    <svg
      width="18"
      height="18"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.34"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...props}
    />
  );
}

export const WriteIcon = () => (
  <Icon>
    <path d="M8 12.75v-9.5M3.75 7.5 8 3.25l4.25 4.25" />
  </Icon>
);

export const CheckIcon = () => (
  <Icon>
    <path d="m3.5 8.5 3 3 6-7" />
  </Icon>
);

/** A slider: set the value yourself. */
export const AdjustIcon = () => (
  <Icon>
    <path d="M1.75 8h4.5M11.25 8h3" />
    <circle cx="8.75" cy="8" r="2.5" />
  </Icon>
);

export const ChevronIcon = () => (
  <svg width="8" height="8" viewBox="0 0 8 8" fill="none" stroke="currentColor" strokeWidth="1.25" aria-hidden="true">
    <path d="m1.5 5 2.5-2.5L6.5 5" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export const ReplayIcon = () => (
  <Icon>
    <path d="M2.75 8a5.25 5.25 0 1 0 1.6-3.77" />
    <path d="M2.75 2.75v2.5h2.5" />
  </Icon>
);

export const DownloadIcon = () => (
  <Icon>
    <path d="M8 2.75v7.5" />
    <path d="m4.75 7 3.25 3.25L11.25 7" />
    <path d="M3 13.25h10" />
  </Icon>
);

export const AlertIcon = () => (
  <Icon>
    <circle cx="8" cy="8" r="5.75" />
    <path d="M8 5v3.25" />
    <path d="M8 10.75h.01" strokeWidth="2" />
  </Icon>
);

export const SunIcon = () => (
  <Icon>
    <circle cx="8" cy="8" r="2.75" />
    <path d="M8 1.75v1.25M8 13v1.25M1.75 8H3M13 8h1.25M3.6 3.6l.9.9M11.5 11.5l.9.9M3.6 12.4l.9-.9M11.5 4.5l.9-.9" />
  </Icon>
);

export const MoonIcon = () => (
  <Icon>
    {/* Nudged so its weight, not its outline, sits in the middle. */}
    <path transform="translate(.6 -.35)" d="M13.25 9.6A5.5 5.5 0 0 1 6.4 2.75a5.5 5.5 0 1 0 6.85 6.85Z" />
  </Icon>
);

export const GitHubIcon = () => (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
    <path d="M8 .2a8 8 0 0 0-2.53 15.6c.4.07.55-.17.55-.38v-1.35c-2.23.48-2.7-1.07-2.7-1.07-.36-.92-.89-1.17-.89-1.17-.73-.5.06-.49.06-.49.8.06 1.23.83 1.23.83.72 1.22 1.88.87 2.33.66.07-.52.28-.87.5-1.07-1.78-.2-3.65-.89-3.65-3.95 0-.87.31-1.59.83-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.22 2.2.82a7.6 7.6 0 0 1 4 0c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.28.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48v2.2c0 .21.15.46.55.38A8 8 0 0 0 8 .2Z" />
  </svg>
);

/** The Scriptify mark, a pen nib whose slit is an S. Same path as public/favicon.svg, cropped to the nib. */
export const Mark = () => (
  <svg className="mark" width="15" height="22" viewBox="17 1 66 98" aria-hidden="true">
    <path
      fill="currentColor"
      d="M46.66 99C46.59 94.11 46.33 90.26 47.75 85.45C48.47 83.03 49.51 80.79 50.74 78.58C52.99 74.53 57 69.59 55.78 64.71C54.76 60.63 50.73 58.39 47.39 56.39C45.97 55.54 44.56 54.69 43.21 53.72C40.24 51.59 37.74 49.04 36.16 45.69C35.04 43.32 34.5 40.75 34.59 38.12C34.87 30.52 40.3 24.14 47.41 21.83C48.74 21.4 50.33 20.84 51.62 21.6C53.4 22.66 53.49 25.21 51.79 26.4C51.19 26.82 50.51 26.89 49.83 27.12C49.16 27.34 48.53 27.62 47.91 27.96C43.58 30.34 40.53 35.55 42.42 40.45C43.92 44.31 47.87 46.28 51.3 48.12C52.72 48.87 54.12 49.63 55.48 50.49C58.38 52.35 60.91 54.58 62.74 57.54C64.17 59.86 65.04 62.44 65.27 65.16C65.82 71.69 62.85 76.74 59.19 81.82C57.28 84.47 55.42 86.94 54.38 90.09C53.44 92.99 53.38 95.99 53.34 99C56.34 94.87 59.72 91.05 63.02 87.15C70.49 78.31 77.98 68.73 81.13 57.39C81.91 54.55 82.56 51.02 82.61 48.08C82.75 38.91 77.31 30.71 72.86 23.11C71.09 20.09 69.39 17.03 67.99 13.81C66.98 11.46 66.13 9.06 65.53 6.57C65.37 5.94 65.24 5.31 65.11 4.67C65 4.11 64.92 3.44 64.72 2.91C64.54 2.43 64.36 1.99 63.96 1.64C63.48 1.21 63.06 1.13 62.45 1.03C62.07 0.97 61.51 1 61.11 1C60.31 0.99 59.5 1 58.7 1C55.9 1 53.1 1 50.3 1C47.4 1 44.5 1 41.6 1C40.75 1 39.9 1 39.04 1C38.65 1 38.07 0.97 37.69 1.02C37.11 1.09 36.64 1.16 36.15 1.54C35.12 2.35 34.97 4.32 34.71 5.55C33.61 10.62 31.56 15.2 29.07 19.72C25.53 26.17 20.93 32.61 18.73 39.66C16.95 45.35 17.1 50.04 18.46 55.79C21.31 67.82 29.16 77.9 36.98 87.15C40.28 91.05 43.66 94.87 46.66 99Z"
    />
  </svg>
);
