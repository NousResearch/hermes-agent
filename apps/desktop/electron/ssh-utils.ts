// Ceiling for configured budgets, matching backend-probes.ts: a typo can't
// hang boot for minutes, and 120s absorbs even lossy cold links.
export const MAX_SSH_BUDGET_TIMEOUT_MS = 120_000

/**
 * Turn a `desktop.ssh_connect_timeout` / `desktop.ssh_forward_timeout` value
 * from config.yaml (whole seconds) into a budget in ms. The connect budget is
 * passed to ssh as `-o ConnectTimeout` on the command line, so the user's SSH
 * config file cannot raise it (#132508): these keys are the only knob.
 *
 * Strict on purpose. Only a positive whole number counts; `45s`, `1.5`, `0`
 * and anything else return undefined so the caller keeps the default instead
 * of booting with a budget shorter than the one that was already too short.
 */
export function resolveSshBudgetMs(raw: unknown): number | undefined {
  const text = typeof raw === 'number' ? String(raw) : typeof raw === 'string' ? raw.trim() : ''

  if (!/^\d+$/.test(text)) {
    return undefined
  }

  const seconds = Number(text)

  if (!Number.isSafeInteger(seconds) || seconds <= 0) {
    return undefined
  }

  return Math.min(seconds * 1000, MAX_SSH_BUDGET_TIMEOUT_MS)
}

// Token / secret redaction

const _REDACTIONS: Array<[RegExp, string]> = [
  [/(HERMES_DASHBOARD_SESSION_TOKEN=)(\S+)/g, '$1<redacted>'],
  [/(X-Hermes-Session-Token["']?\s*[:=]\s*["']?)([^\s"'&]+)/gi, '$1<redacted>'],
  [/(Authorization["']?\s*:\s*Bearer\s+)(\S+)/gi, '$1<redacted>'],
  [/([?&](?:token|ticket)=)([^\s&"']+)/gi, '$1<redacted>'],
  // SSH target with a non-numeric segment where a port belongs
  // (user@host:SECRET or user@host:SECRET:22). A mistyped password in the
  // host field must never reach logs / debug shares verbatim.
  [/(\S+@[^\s:]+):(?!\d+\b)[^\s:]+/g, '$1:<redacted>']
]

export function redactSecrets(text: unknown): string {
  let out = String(text == null ? '' : text)

  for (const [re, repl] of _REDACTIONS) {
    out = out.replace(re, repl)
  }

  return out
}
