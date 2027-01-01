import { windowPrimaryRowId } from '@/app/gateway/hooks/cloud-primary'
import { clearCloudSignInRefused, cloudSignInRefusalHere, cloudSignInRefusedHere } from '@/lib/cloud-signin-refusal'
import { wakingWhile } from '@/lib/cloud-waking'
import { CLOUD_WAKE_TIMEOUT_MS } from '@/lib/with-timeout'
import { cloudDialFailure, noteCloudDialFailure } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { $windowMachineUpdating } from '@/store/machine-updating'
import { notify } from '@/store/notifications'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $gatewayState } from '@/store/session'

/**
 * The window's own Cloud machine, reached only on the user's word. Every automatic path leaves a
 * Cloud primary that is asleep, waking or parked on its Sign in again prompt alone (INTENT:
 * background never wakes); these are the two user acts that reach it. Each redials it as the
 * manual Reconnect does (or joins the dial already in flight) and waits for its socket inside the
 * one wake budget (CLOUD_WAKE_TIMEOUT_MS), saying "Waking <name>…" while it cold-starts, so the open
 * that follows finds it up.
 */

/** The user's own open of an agent (a row click, Open chat) on the window's machine. Agents on
 *  another machine dial their own route and need nothing here. */
export async function redialWindowMachineForUserOpen(connectionId: null | string | undefined): Promise<void> {
  if (machineOrderKey(connectionId ?? null) !== machineOrderKey(windowMachineRow())) {
    return
  }

  // No redial reaches a machine that is being updated: the open stops here, on that reason.
  const updating = $windowMachineUpdating.get()

  if (updating) {
    throw updating.refusal
  }

  await redialParkedCloudWindowMachine()

  // The dial met a refused Nous login: its Sign in again prompt is the answer, so the open stops
  // here with that refusal (the opener shows nothing beside the prompt), never on a later
  // "gateway is not connected" that would read as a second failure.
  const row = windowCloudRow()
  const refusal = row ? cloudSignInRefusalHere(row.id) : null

  if (refusal) {
    throw refusal
  }
}

/** A Nous sign-in succeeded with *refused* the machines it lifted in this window: the window parked on
 *  one of them redials it (the sign-in was the user's request to reach it; a pop-out parked at its
 *  open has no row to click). A window whose machine is merely asleep is left asleep. */
export async function redialAfterNousSignIn(refused: ReadonlySet<string>): Promise<void> {
  const row = windowCloudRow()

  if (row && refused.has(row.id)) {
    await redialParkedCloudWindowMachine()
  }
}

/** The user's own act reaching the window's Cloud machine (an agent open, a sign-in it asked for). */
export async function redialParkedCloudWindowMachine(): Promise<void> {
  const row = windowCloudRow()

  if (!row || $gatewayState.get() === 'open') {
    return
  }

  // A new ask of the user's: neither a real failure nor a refusal the last one met stands until this
  // one meets it (a cancelled sign-in must not block the next click); a refusal it meets stops it.
  noteCloudDialFailure(row.id, null)
  clearCloudSignInRefused(row.id)
  // One user act keeps reaching inside the budget only while the machine is cold-starting (an attempt
  // that joined the app start's dial can time out mid-start). A refused login stops it (its prompt is
  // up), and so does a real failure (stopped, access lost): it is shown with its reason, never retried.
  const deadline = Date.now() + CLOUD_WAKE_TIMEOUT_MS

  const reach = async () => {
    // The user moving the window to another machine ends this ask: it never reaches the new one.
    const stillHere = () => windowCloudRow()?.id === row.id

    while (stillHere() && $gatewayState.get() !== 'open' && !cloudSignInRefusedHere(row.id) && Date.now() < deadline) {
      if ($gatewayState.get() !== 'connecting') {
        await reconnectGateway()
      }

      await settledWithin(deadline - Date.now())

      if (!stillHere()) {
        return
      }

      const failure = cloudDialFailure(row.id)

      if (failure) {
        notify({ kind: 'error', message: failure, title: row.label || row.id })

        return
      }

      if ($gatewayState.get() !== 'open') {
        await new Promise(resolve => setTimeout(resolve, RETRY_PAUSE_MS))
      }
    }
  }

  await wakingWhile(row.id, row.label || row.id, reach())
}

/** The window's own machine is a Cloud row whose socket is down (asleep, waking, or waiting on a
 *  sign-in): available, never a failure the window reports (its chat list says nothing). */
export function windowCloudMachineParked(): boolean {
  const row = windowCloudRow()

  return $gatewayState.get() !== 'open' && Boolean(row) && !cloudDialFailure(row?.id)
}

/** Resolves once the window's dial settles (open, or failed: a refusal then shows its prompt), or
 *  when *ms* passes. */
function settledWithin(ms: number): Promise<void> {
  if ($gatewayState.get() !== 'connecting') {
    return Promise.resolve()
  }

  return new Promise(resolve => {
    const timer = setTimeout(done, ms)
    const off = $gatewayState.listen(state => state !== 'connecting' && done())

    function done() {
      clearTimeout(timer)
      off()
      resolve()
    }
  })
}

const RETRY_PAUSE_MS = 2_000

function windowCloudRow() {
  const id = windowMachineRow()

  return $connectionsRegistry.get()?.connections.find(entry => entry.id === id && entry.cloudMachineId)
}

/** Its live connection, else its primary ROW (a parked Cloud primary has no live connection yet). */
function windowMachineRow(): null | string {
  return $activeConnectionId.get() ?? windowPrimaryRowId($connectionsRegistry.get(), $primaryGatewayRoute.get())
}
