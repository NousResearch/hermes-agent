import { useState } from "react";
import { AlertTriangle, RefreshCw, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { useI18n } from "@/i18n";
import { en } from "@/i18n/en";
import type { SidebarStatus } from "@/hooks/useSidebarStatus";

/**
 * Top-of-app banner shown when `useSidebarStatus` reports `unreachable`
 * (transport failure) or `error` (HTTP error from a responding backend).
 * Mount keyed by `status.kind` only while failing so recovery clears dismiss state.
 */
export function DashboardOfflineBanner({
  status,
  retry,
}: DashboardOfflineBannerProps) {
  const { t } = useI18n();
  const [dismissed, setDismissed] = useState(false);

  if ((status.kind !== "unreachable" && status.kind !== "error") || dismissed) {
    return null;
  }

  const isHttpError = status.kind === "error";
  const title = isHttpError
    ? (t.app.statusErrorBannerTitle ?? en.app.statusErrorBannerTitle!)
    : (t.app.offlineBannerTitle ?? en.app.offlineBannerTitle!);
  const body = isHttpError
    ? (t.app.statusErrorBannerBody ?? en.app.statusErrorBannerBody!)
    : (t.app.offlineBannerBody ?? en.app.offlineBannerBody!);
  const retryLabel = t.app.offlineRetry ?? en.app.offlineRetry!;
  const dismissLabel = t.app.dismiss ?? en.app.dismiss!;

  return (
    <div
      role="alert"
      aria-live="polite"
      className={cn(
        "flex items-center justify-between gap-3",
        "border-b border-destructive/40 bg-destructive/10",
        "px-4 py-1.5 text-xs text-destructive",
      )}
    >
      <div className="flex min-w-0 items-center gap-2">
        <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden />
        <span className="truncate font-mondwest text-display tracking-[0.08em] uppercase">
          {title}
        </span>
        <span className="hidden truncate text-text-secondary sm:inline">
          {body}
        </span>
      </div>

      <div className="flex shrink-0 items-center gap-1">
        <button
          type="button"
          aria-label={retryLabel}
          onClick={retry}
          className={cn(
            "inline-flex items-center gap-1.5",
            "rounded-sm px-2 py-1",
            "font-mondwest text-display tracking-[0.08em] uppercase",
            "text-destructive transition-colors",
            "hover:bg-destructive/15",
            "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-destructive/50",
          )}
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden />
          {retryLabel}
        </button>
        <button
          type="button"
          aria-label={dismissLabel}
          onClick={() => setDismissed(true)}
          className={cn(
            "inline-flex h-7 w-7 items-center justify-center",
            "rounded-sm text-destructive transition-colors",
            "hover:bg-destructive/15",
            "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-destructive/50",
          )}
        >
          <X className="h-3.5 w-3.5" aria-hidden />
        </button>
      </div>
    </div>
  );
}

interface DashboardOfflineBannerProps {
  status: SidebarStatus;
  retry: () => void;
}
