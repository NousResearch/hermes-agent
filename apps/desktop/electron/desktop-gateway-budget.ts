// `desktop.gateway_start_budget` (seconds of wall clock).
//
// A local gateway cold start (MCP discovery per profile, model warmup) can outlive the deadline one
// `hermes gateway ensure` runs under, and boot used to fail there with "Gateway starting
// (deadline)". While ensure keeps answering `starting` an owner is provably coming up, so boot now
// keeps attaching to it inside this budget (local-gateway.ts) instead of stopping on a red dialog.
// 0 restores failing at the first `starting` answer; a peer that cannot be reached fails on the
// first attempt whatever this says.
//
// Read once, before the first window, from the same file text as the launch keys (desktop-ssh-budgets.ts
// is the sibling reader for the SSH budgets).

import { GATEWAY_STARTING_BUDGET_MS } from './local-gateway'

/** A budget longer than this is a typo, not a plan: boot must end somewhere. */
export const MAX_GATEWAY_START_BUDGET_S = 900

const KEY = 'gateway_start_budget'

/** The raw value of the key under a top-level `desktop:` mapping; undefined when it is not set. */
function rawGatewayStartBudget(yamlText: string): string | undefined {
  const lines = String(yamlText ?? '').split(/\r?\n/)
  const start = lines.findIndex(line => /^desktop:\s*(#.*)?$/.test(line))

  for (let i = start + 1; start >= 0 && i < lines.length && !/^[^\s#]/.test(lines[i]); i += 1) {
    const keyed = new RegExp(`^ {2}${KEY}:\\s*(.*?)\\s*$`).exec(lines[i])
    const value = keyed?.[1].replace(/\s+#.*$/, '').trim().replace(/^(['"])(.*)\1$/, '$2')

    if (keyed && value) {
      return value
    }
  }

  return undefined
}

/**
 * Read the budget out of `config.yaml` text. Same narrow shape as the launch keys: two-space
 * indented under a top-level `desktop:`. Anything but a whole number of seconds is ignored with one
 * warning, so a typo keeps the default instead of cutting a boot short; a larger number is capped.
 */
export function readGatewayStartBudgetMs(
  yamlText: string,
  log: Pick<Console, 'log' | 'warn'> = console
): number {
  const raw = rawGatewayStartBudget(yamlText)
  const seconds = raw === undefined ? NaN : Number(raw)

  if (!Number.isInteger(seconds) || seconds < 0) {
    if (raw !== undefined) {
      log.warn(
        `[hermes] config.yaml: desktop.${KEY} was ignored. It takes a whole number of seconds (0 to ${MAX_GATEWAY_START_BUDGET_S}); keeping ${GATEWAY_STARTING_BUDGET_MS / 1000}.`
      )
    }

    return GATEWAY_STARTING_BUDGET_MS
  }

  const capped = Math.min(seconds, MAX_GATEWAY_START_BUDGET_S)
  log.log(`[hermes] desktop.${KEY} from config.yaml: ${capped}s`)

  return capped * 1000
}
