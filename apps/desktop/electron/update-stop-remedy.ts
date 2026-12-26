/** Name the stop the updater already recorded, instead of a bare "exit 1" dialog. */

import fs from 'node:fs'
import path from 'node:path'

/** The closed token set `hermes_cli.update_receipt.record_stop_reason` records. */
const STOP_CLASS_TOKEN = /^[a-z][a-z0-9_]{0,39}$/

const UPDATES_GUIDE = 'https://hermes-agent.nousresearch.com/docs/getting-started/updating'
export const ROLLBACK_GUIDE = `${UPDATES_GUIDE}#rolling-back-to-an-older-release`

export interface UpdateStop {
  stopClass: string
  outcome: string
}

export interface UpdateStopExplanation {
  /** Dialog headline: says what happened to the install, not that it "failed". */
  message: string
  /** Dialog body: the stop, why it is the whole story, and where the way out is. */
  detail: string
}

/**
 * Receipts live under the ROOT home: `hermes -p <name> update` files its receipt
 * in `<root>/logs/update_receipts/`, and the hand-off script resolves the same
 * root before it reads the receipt back (scripts/desktop-update/posix.sh,
 * `update_committed_after_exit`). A profile home passed here therefore still
 * reads the root's store.
 */
export function receiptDirectory(hermesHome: string): string {
  const home: string = path.resolve(hermesHome)
  const root: string = path.basename(path.dirname(home)) === 'profiles' ? path.dirname(path.dirname(home)) : home

  return path.join(root, 'logs', 'update_receipts')
}

/**
 * The update pointers, in the order a reader tries them: `latest-update.json`
 * (update receipts only), then `latest.json`. A reader falls to the next one
 * when a pointer is missing or unreadable, or does not hold what it needs: an
 * install from before the split, or a run a pre-PMF-01 parent closed (its
 * writer only rewrites `latest.json`) while `latest-update.json` keeps the
 * new completion child's open copy.
 */
export const UPDATE_RECEIPT_POINTERS = ['latest-update.json', 'latest.json'] as const

/**
 * Read the completed receipt that belongs to this hand-off.
 *
 * `correlation_id` is the hand-off `run_id` (the launcher exports it as
 * `HERMES_UPDATE_CORRELATION_ID`), so a receipt left behind by an earlier run
 * cannot explain this one. A record still `running` keeps `finished_at` null and
 * never matches — the same rule the hand-off script applies before it trusts an
 * outcome. The first pointer holding this run closed decides. Missing or
 * unexpected data leaves the hand-off's own message in place.
 */
function readFinishedRun(hermesHome: string, correlationId: string | null): Record<string, unknown> | null {
  if (!correlationId) {
    return null // no run identity: a receipt on disk cannot be attributed to this result
  }

  const dir = receiptDirectory(hermesHome)

  for (const name of UPDATE_RECEIPT_POINTERS) {
    let parsed: any

    try {
      parsed = JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8'))
    } catch {
      continue // missing or unreadable: the next pointer
    }

    if (!parsed || typeof parsed !== 'object' || parsed.correlation_id !== correlationId) {
      continue
    }

    if (typeof parsed.finished_at !== 'string' || parsed.finished_at === '') {
      continue // still running here: its outcome is not written in this pointer
    }

    return parsed
  }

  return null
}

export function readStoppedRun(hermesHome: string, correlationId: string | null): UpdateStop | null {
  const receipt = readFinishedRun(hermesHome, correlationId)

  if (!receipt || (receipt.outcome !== 'failed' && receipt.outcome !== 'refused')) {
    return null
  }

  const stopClass = typeof receipt.stop_class === 'string' ? receipt.stop_class : ''

  return STOP_CLASS_TOKEN.test(stopClass) ? { stopClass, outcome: receipt.outcome } : null
}

/** A successful update may still owe a manual gateway migration. */
export function readGatewayMigrationBlocker(hermesHome: string, correlationId: string | null): string | null {
  const receipt = readFinishedRun(hermesHome, correlationId)

  if (
    !receipt ||
    (receipt.outcome !== 'success' && receipt.outcome !== 'partial') ||
    !Array.isArray(receipt.followups)
  ) {
    return null
  }

  const blocker = receipt.followups.find(item => item?.step === 'gateway_migration' && typeof item.reason === 'string')

  return blocker?.reason.trim() || null
}

/**
 * What each recorded stop means for the user, where the receipt alone is enough
 * to say it. Kept to the stops whose remedy the CLI already owns: a token with
 * no entry keeps the generic failure dialog rather than a guessed explanation.
 *
 * `downgrade_refused` is the refusal `hermes_cli/update_downgrade_guard.py`
 * prints before anything moves (the receipt records the exit, not that text), so
 * the remedy here is the one the guide names: follow the checkout's channel.
 */
const STOP_EXPLANATIONS: Record<string, UpdateStopExplanation> = {
  downgrade_refused: {
    message: 'Hermes kept your install: the offered release is older than it',
    detail:
      'The updater refused to move this install back to the release it offered, because that release predates the ' +
      'gateway runtime your session stores already use. Downgrading is unsupported, and nothing was changed: you are ' +
      'still on the version you had.\n\n' +
      'To follow this checkout instead of the release channel, run `hermes update --set-channel main`, or pick a ' +
      `channel in About ▸ Updates.\n\n${UPDATES_GUIDE}`
  },
  incompatible_saved_state: {
    message: 'Hermes kept your install: the target release cannot read saved state',
    detail:
      'The updater refused to move this install because at least one profile holds saved-state features the target ' +
      'release does not support. Nothing was changed: you are still on the version you had.\n\n' +
      'Open the update log to see the affected profile and blocking features. Finish or clear that work first, ' +
      'pick a matching channel in About ▸ Updates, or restore a snapshot taken before the ' +
      `change.\n\n${ROLLBACK_GUIDE}`
  },
  state_compat_unverified: {
    message: 'Hermes kept your install: saved-state compatibility could not be verified',
    detail:
      'The updater stopped before changing this install because it could not inspect a profile state database or ' +
      'the target release to verify saved-state compatibility. Nothing was changed: you are still on the version ' +
      'you had.\n\n' +
      'Open the update log (or run `hermes update --check-state-compat` to check local profile databases) for the ' +
      `exact error, then resolve it before retrying or picking a channel in About ▸ Updates.\n\n${ROLLBACK_GUIDE}`
  }
}

export function explainUpdateStop(stopClass: string | null): UpdateStopExplanation | null {
  return stopClass === null
    ? null
    : Object.prototype.hasOwnProperty.call(STOP_EXPLANATIONS, stopClass)
      ? STOP_EXPLANATIONS[stopClass]
      : null
}
