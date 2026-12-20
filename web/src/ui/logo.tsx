import type React from "react";

export interface LogoMarkProps
  extends Omit<React.SVGProps<SVGSVGElement>, "width" | "height" | "title"> {
  size?: number | string;
  title?: string;
}

export function LogoMark({
  size = 24,
  title,
  className,
  strokeWidth = 1.6,
  ...props
}: LogoMarkProps): React.JSX.Element {
  return (
    <svg
      {...props}
      aria-hidden={title ? undefined : true}
      aria-label={title}
      className={["shrink-0", className].filter(Boolean).join(" ")}
      fill="none"
      focusable="false"
      height={size}
      role={title ? "img" : undefined}
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth={strokeWidth}
      viewBox="0 0 24 24"
      width={size}
    >
      {title ? <title>{title}</title> : null}
      <path d="M12 2.75 21.25 8v8L12 21.25 2.75 16V8L12 2.75Z" />
      <path d="M7.25 12h9.5M12 7.25v9.5" opacity="0.7" />
      <circle cx="12" cy="12" r="2.35" />
    </svg>
  );
}
