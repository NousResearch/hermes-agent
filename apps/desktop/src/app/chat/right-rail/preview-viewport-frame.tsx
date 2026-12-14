/**
 * Applies a tab's temporary viewport (`preview-viewport.ts`) to the element
 * hosting its page, and shows the user that the size is borrowed.
 *
 * The host keeps its classes; the lease only adds inline size + scale, and
 * removing them hands the page straight back to the pane's own size.
 */

import { useStore } from "@nanostores/react";
import { type RefObject, useLayoutEffect } from "react";

import { Codicon } from "@/components/ui/codicon";
import { useI18n } from "@/i18n";

import { $previewViewports, clearPreviewViewport } from "./preview-viewport";

const LEASE_STYLE = [
  "width",
  "height",
  "left",
  "top",
  "right",
  "bottom",
  "transform",
  "transformOrigin",
  "boxShadow",
] as const;

/** Fit `width`×`height` CSS px into a frame, never enlarging. */
export function viewportFit(
  frame: { height: number; width: number },
  width: number,
  height: number,
) {
  const scale = Math.min(1, frame.width / width, frame.height / height);

  return { left: Math.max(0, (frame.width - width * scale) / 2), scale };
}

export function usePreviewViewportFrame(
  tabId: string | undefined,
  frameRef: RefObject<HTMLElement | null>,
  hostRef: RefObject<HTMLElement | null>,
): void {
  const lease = useStore($previewViewports)[tabId ?? ""];
  const width = lease?.width;
  const height = lease?.height;

  useLayoutEffect(() => {
    const frame = frameRef.current;
    const host = hostRef.current;

    if (!frame || !host || !width || !height) {
      return;
    }

    const fit = () => {
      const { left, scale } = viewportFit(
        { height: frame.clientHeight, width: frame.clientWidth },
        width,
        height,
      );
      Object.assign(host.style, {
        bottom: "auto",
        boxShadow: "0 0 0 1px var(--border)",
        height: `${height}px`,
        left: `${left}px`,
        right: "auto",
        top: "0px",
        transform: `scale(${scale})`,
        transformOrigin: "0 0",
        width: `${width}px`,
      });
    };

    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(frame);

    return () => {
      observer.disconnect();

      for (const key of LEASE_STYLE) {
        host.style[key] = "";
      }
    };
  }, [frameRef, height, hostRef, width]);
}

/** "390 × 844 · Restore" on the pane while a temporary viewport is applied. */
export function PreviewViewportBadge({ tabId }: { tabId: string | undefined }) {
  const { t } = useI18n();
  const lease = useStore($previewViewports)[tabId ?? ""];

  if (!tabId || !lease) {
    return null;
  }

  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-3 z-10 flex justify-center px-3">
      <div
        className="pointer-events-auto flex items-center gap-1.5 rounded-full border border-border/70 bg-background/95 py-1 pr-1 pl-2.5 text-xs text-foreground shadow-lg"
        data-preview-viewport={`${lease.width}x${lease.height}`}
      >
        <Codicon name="device-mobile" size="0.8125rem" />
        <span className="font-medium tabular-nums">
          {t.preview.viewportBadge(lease.width, lease.height)}
        </span>
        <button
          className="rounded-full px-2 py-0.5 font-medium text-muted-foreground hover:bg-accent hover:text-foreground"
          onClick={() => clearPreviewViewport(tabId)}
          type="button"
        >
          {t.preview.viewportRestore}
        </button>
      </div>
    </div>
  );
}
