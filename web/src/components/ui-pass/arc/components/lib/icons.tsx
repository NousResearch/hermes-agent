import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";

type IconProps = {
  icon: IconSvgElement;
  size?: 14 | 16 | 18 | 20;
  className?: string;
};

/** Decorative stroke icon. Put the accessible name on the enclosing control. */
export function Icon({ icon, size = 16, className }: IconProps) {
  return <HugeiconsIcon icon={icon} size={size} strokeWidth={1.6} color="currentColor" className={className} aria-hidden="true" />;
}

/** Stop: a solid rounded square, the media-control shape, half the icon box so it reads at the weight of its neighbours. Hugeicons' Square01Icon is the math "x squared" glyph, so never use it for stop. */
export const StopGlyph: IconSvgElement = [["rect", { x: "5.5", y: "5.5", width: "13", height: "13", rx: "3", fill: "currentColor", key: "0" }]];
