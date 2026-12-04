import { useState } from "react";
import { Info, X } from "lucide-react";
import { useI18n } from "@/i18n";

/**
 * `hermes dashboard` is deprecated: one notice above every page, dismissed for the browser session.
 * Print-only, like the CLI's startup line (`hermes_cli/subcommands/dashboard.py::DASHBOARD_DEPRECATION`,
 * which carries the same wording).
 */
const STORAGE_KEY = "dashboardDeprecatedBannerDismissed";
export const DASHBOARD_DEPRECATED_TEXT =
  "The Web Dashboard is deprecated: the gateway's Webapp (`hermes webapp`) and Hermes Desktop replace it. See what a move would do with `hermes gateway migrate --backends --apply --dry-run`.";

function readDismissed(): boolean {
  try {
    return sessionStorage.getItem(STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

export function DashboardDeprecatedBanner() {
  const { t } = useI18n();
  const [dismissed, setDismissed] = useState(readDismissed);
  if (dismissed) return null;

  const dismiss = () => {
    try {
      sessionStorage.setItem(STORAGE_KEY, "1");
    } catch {
      /* ignore */
    }
    setDismissed(true);
  };

  return (
    <div
      role="status"
      data-testid="dashboard-deprecated-banner"
      className="flex items-center gap-2 border-b border-sky-500/40 bg-sky-500/10 px-4 py-1.5 text-xs text-sky-200"
    >
      <Info className="h-3.5 w-3.5 shrink-0" />
      <span className="min-w-0 flex-1">
        {t.app.dashboardDeprecatedBanner ?? DASHBOARD_DEPRECATED_TEXT}
      </span>
      <button
        type="button"
        aria-label={t.app.dismiss ?? "Dismiss"}
        onClick={dismiss}
        className="shrink-0 opacity-70 hover:opacity-100"
      >
        <X className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}
