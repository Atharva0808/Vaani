interface VaaniMarkProps {
  size?: number;
  className?: string;
}

/**
 * Original Vaani enamel tile mark:
 * Deep charcoal-ink tile housing the Devanagari shirorekha + 'व' (Va) counter-bowl,
 * an acoustic reed, and a tactile vermilion record indicator.
 */
export function VaaniMark({ size = 30, className = "" }: VaaniMarkProps) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect width="32" height="32" rx="8.5" fill="#161514" />
      <rect
        x="0.5"
        y="0.5"
        width="31"
        height="31"
        rx="8"
        stroke="#FFFFFF"
        strokeOpacity="0.12"
      />
      <path
        d="M7.25 9.75H24.75"
        stroke="#FAF8F4"
        strokeWidth="2.3"
        strokeLinecap="round"
      />
      <path
        d="M18.5 9.75V23.25"
        stroke="#FAF8F4"
        strokeWidth="2.3"
        strokeLinecap="round"
      />
      <path
        d="M18.5 13.5C16.9 12.25 14.85 11.95 12.95 12.55C10.75 13.25 9.5 15.1 9.5 16.95C9.5 18.85 10.8 20.65 13.05 21.25C14.95 21.75 16.95 21.25 18.5 19.85"
        stroke="#FAF8F4"
        strokeWidth="2.3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M23.25 14V19.8"
        stroke="#FAF8F4"
        strokeWidth="2.15"
        strokeLinecap="round"
      />
      <circle cx="23.25" cy="23.3" r="1.65" fill="#E5482E" />
    </svg>
  );
}
