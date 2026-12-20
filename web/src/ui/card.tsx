import type React from "react";
import { forwardRef } from "react";

export interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
  surface?: "surface" | "elevated" | "inset";
}

const SURFACE_CLASSES: Record<NonNullable<CardProps["surface"]>, string> = {
  surface: "bg-surface",
  elevated: "bg-elevated",
  inset: "bg-inset",
};

export const Card = forwardRef<HTMLDivElement, CardProps>(function Card(
  { surface = "surface", className, children, ...props },
  ref,
) {
  return (
    <div
      {...props}
      className={[
        "rounded-xl border border-line-subtle text-sm shadow-sm",
        SURFACE_CLASSES[surface],
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      data-surface={surface}
      ref={ref}
    >
      {children}
    </div>
  );
});

Card.displayName = "Card";

export type CardHeaderProps = React.HTMLAttributes<HTMLDivElement>;

export const CardHeader = forwardRef<HTMLDivElement, CardHeaderProps>(function CardHeader(
  { className, children, ...props },
  ref,
) {
  return (
    <div {...props} className={["p-4 pb-3", className].filter(Boolean).join(" ")} ref={ref}>
      {children}
    </div>
  );
});

CardHeader.displayName = "CardHeader";

export type CardTitleProps = React.HTMLAttributes<HTMLHeadingElement>;

export const CardTitle = forwardRef<HTMLHeadingElement, CardTitleProps>(function CardTitle(
  { className, children, ...props },
  ref,
) {
  return (
    <h3
      {...props}
      className={["m-0 font-semibold tracking-tight text-content", className]
        .filter(Boolean)
        .join(" ")}
      ref={ref}
    >
      {children}
    </h3>
  );
});

CardTitle.displayName = "CardTitle";

export type CardContentProps = React.HTMLAttributes<HTMLDivElement>;

export const CardContent = forwardRef<HTMLDivElement, CardContentProps>(function CardContent(
  { className, children, ...props },
  ref,
) {
  return (
    <div {...props} className={["p-4 pt-0", className].filter(Boolean).join(" ")} ref={ref}>
      {children}
    </div>
  );
});

CardContent.displayName = "CardContent";
