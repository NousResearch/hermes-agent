/**
 * Formatting for the context-budget card (`ContextBudgetCard`).
 *
 * The numbers come from an offline ESTIMATE (UTF-8 bytes scaled to tokens), so the
 * formatters keep them plainly readable and never add precision the estimate lacks.
 * A share is only rendered when the model window is known; `null` means unknown and
 * prints nothing rather than a misleading 0%.
 */

/** Group thousands without Intl, so the digits are identical in every locale. */
export function formatTokenCount(n: number): string {
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

/** "12.3% of window", or "" when the window is unknown (never a fake 0%). */
export function windowShare(percent: number | null | undefined): string {
  return percent === null || percent === undefined ? "" : `${percent.toFixed(1)}% of window`;
}
