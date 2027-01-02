import { randomUuid } from '@hermes/shared'
import { atom } from 'nanostores'

import { type CronOwnerScope, deleteCronJob, pauseCronJob, resumeCronJob } from '@/hermes'
import { currentRuntimeLocale } from '@/i18n'
import { readJson, writeJson } from '@/lib/storage'
import { notifyError } from '@/store/notifications'

import { isRoutineListed } from './routine-machines'
import { routinesCopy } from './routines-copy'

// Delete with Undo. A real delete destroys the routine's run history, so Delete only HOLDS it while the
// "deleted" banner is up: the routine is paused on its owner (it cannot fire) and hidden from the list.
// Undo restores it exactly (resumed only if it was on); dismissing the banner, deleting another
// routine, leaving Routines or closing the window makes the delete final.
//
// A held delete is also written down, so a window that closes or crashes mid-hold is finished on the
// next launch. Every step is ordered to fail toward NOT deleting the wrong thing:
// - hold writes the marker before pausing: a crash after it can only complete what was asked;
// - undo drops the marker before resuming, and waits out an in-flight pause: an undone routine is
//   never deleted later, and resume never overtakes the pause to leave it "restored" but paused;
// - a delete that fails drops the marker and shows the routine again, paused, never hidden and alive;
// - a closing window has nobody to show that failure to, so its marker stays until the delete lands.

/** A routine whose delete is being held. */
export interface HeldRoutine {
  id: string
  name: string
  /** Its owner, the agent on its machine: every call (pause, resume, delete) reaches that owner. */
  scope: CronOwnerScope & { connectionId: null | string; profile: string }
  /** It was on, so it was paused for the hold and Undo resumes it. */
  resume: boolean
}

/** The owner calls the hold makes; the routine API in the app, fakes in tests. */
export interface HeldDeleteBackend {
  isListed: (id: string, scope: CronOwnerScope) => Promise<boolean>
  pause: (id: string, scope: CronOwnerScope) => Promise<unknown>
  resume: (id: string, scope: CronOwnerScope) => Promise<unknown>
  remove: (id: string, scope: CronOwnerScope) => Promise<unknown>
}

export const ROUTINE_BACKEND: HeldDeleteBackend = {
  isListed: isRoutineListed,
  pause: pauseCronJob,
  remove: deleteCronJob,
  resume: resumeCronJob
}

/** Every window's held deletes on this device, each naming its owner and the window holding it. */
const MARKERS_KEY = 'hermes.desktop.routines.heldDeletes.v1'
/** A holding window re-stamps its marker this often... */
const BEAT_MS = 10_000
/** ...so a marker unstamped this long has no live window left to finish it. */
export const ABANDONED_AFTER_MS = 60_000

interface Marker extends HeldRoutine {
  holder: string
  beat: number
}

let windowId: null | string = null

/** This window's holder id, drawn on first use. */
function thisWindow(): string {
  windowId ??= randomUuid()

  return windowId
}

function readMarkers(): Marker[] {
  const stored = readJson<unknown>(MARKERS_KEY)

  return Array.isArray(stored) ? stored.filter(isMarker) : []
}

function isMarker(value: unknown): value is Marker {
  const marker = value as Partial<Marker> | null

  return Boolean(
    marker &&
      typeof marker.id === 'string' &&
      typeof marker.holder === 'string' &&
      typeof marker.beat === 'number' &&
      typeof marker.scope?.profile === 'string'
  )
}

const sameRoutine = (a: HeldRoutine, b: HeldRoutine) =>
  a.id === b.id && a.scope.profile === b.scope.profile && (a.scope.connectionId ?? '') === (b.scope.connectionId ?? '')

function writeMarkers(markers: Marker[]) {
  writeJson(MARKERS_KEY, markers.length ? markers : null)
}

function dropMarker(routine: HeldRoutine) {
  writeMarkers(readMarkers().filter(marker => !sameRoutine(marker, routine)))
}

function stampMarker(routine: HeldRoutine, nowMs: number) {
  const others = readMarkers().filter(marker => !sameRoutine(marker, routine))
  writeMarkers([...others, { ...routine, beat: nowMs, holder: thisWindow() }])
}

/** The routine this window holds a delete for: hidden from every list while it is set. */
export const $heldRoutine = atom<HeldRoutine | null>(null)

/** The pause an active hold is still waiting on; Undo must never resume before it lands. */
let pendingPause: null | { promise: Promise<unknown>; routine: HeldRoutine } = null

let beat: null | ReturnType<typeof setInterval> = null

function stopBeat() {
  if (beat !== null) {
    clearInterval(beat)
    beat = null
  }
}

function startBeat(routine: HeldRoutine) {
  stopBeat()
  beat = setInterval(() => stampMarker(routine, Date.now()), BEAT_MS)
}

const isGone = (error: unknown) => /\bjob not found\b/i.test(error instanceof Error ? error.message : String(error))

/** Delete a routine whose delete may already have landed (its answer lost, or another window's): only
 *  while its own agent still lists it. A backend that predates the exact lookup would pass a repeated
 *  delete on to another agent holding the same id. */
async function removeIfListed(routine: HeldRoutine, backend: HeldDeleteBackend): Promise<void> {
  if (!(await backend.isListed(routine.id, routine.scope))) {
    return
  }

  try {
    await backend.remove(routine.id, routine.scope)
  } catch (error) {
    if (!isGone(error)) {
      throw error
    }
  }
}

/** Hold `routine`'s delete. Any delete already held is made final first (one banner at a time); if
 *  that fails, its error is thrown and nothing new is held. A failed pause puts everything back. */
export async function holdRoutineDelete(routine: HeldRoutine, backend: HeldDeleteBackend): Promise<void> {
  await commitHeldRoutine(backend)

  stampMarker(routine, Date.now())
  $heldRoutine.set(routine)

  if (routine.resume) {
    let pause: null | Promise<unknown> = null

    try {
      pause = backend.pause(routine.id, routine.scope)
      pendingPause = { promise: pause, routine }
      await pause
    } catch (error) {
      $heldRoutine.set(null)
      dropMarker(routine)

      throw error
    } finally {
      if (pause && pendingPause?.promise === pause) {
        pendingPause = null
      }
    }
  }

  // An Undo or a commit that landed during the pause owns the routine now.
  if ($heldRoutine.get() === routine) {
    startBeat(routine)
  }
}

/** Undo: the routine comes back as it was. Returns it (the page selects it again), or null when
 *  nothing is held. A failed resume is thrown: the routine is back, still paused. */
export async function undoHeldRoutine(backend: HeldDeleteBackend): Promise<HeldRoutine | null> {
  const held = $heldRoutine.get()

  if (!held) {
    return null
  }

  const pause = pendingPause?.routine === held ? pendingPause.promise : null

  $heldRoutine.set(null)
  stopBeat()
  dropMarker(held)

  // A pause still in flight must land before resume: otherwise resume could reach the owner first
  // and leave the "restored" routine paused. A failed pause is not Undo's to report.
  if (pause) {
    await pause.catch(() => undefined)

    if (pendingPause?.promise === pause) {
      pendingPause = null
    }
  }

  if (held.resume) {
    await backend.resume(held.id, held.scope)
  }

  return held
}

/** Make the held delete final. A routine already gone counts as deleted; any other failure is thrown,
 *  with the routine shown again, paused. */
export async function commitHeldRoutine(backend: HeldDeleteBackend): Promise<HeldRoutine | null> {
  const held = $heldRoutine.get()

  if (!held) {
    return null
  }

  $heldRoutine.set(null)
  stopBeat()

  try {
    await removeIfListed(held, backend)
  } finally {
    dropMarker(held)
  }

  return held
}

/** The window is about to close: its marker counts as abandoned from now on, so the next launch finishes
 *  the delete however soon it comes. If the close is called off, the next beat takes the marker back. */
export function releaseHeldRoutine(): void {
  const held = $heldRoutine.get()

  if (held) {
    stampMarker(held, 0)
  }
}

/** The window is going away: send the delete, but keep its marker unless the delete is known to have
 *  landed. The request often dies with the window, and the next launch finishes what is still marked. */
export async function commitHeldRoutineOnClose(backend: HeldDeleteBackend): Promise<void> {
  const held = $heldRoutine.get()

  if (!held) {
    return
  }

  releaseHeldRoutine()
  $heldRoutine.set(null)
  stopBeat()

  try {
    await backend.remove(held.id, held.scope)
    dropMarker(held)
  } catch {
    // Kept for the next launch; a routine that turns out to be gone just clears its marker there.
  }
}

/** Finish the deletes a closed or crashed window was holding (its marker stopped beating). Every window
 *  and every visit to Routines asks; one of them does it, taking each marker over first. A delete that
 *  fails says so and is dropped rather than retried later: the routine stays, paused, and the person
 *  decides, so a stale marker never deletes it behind their back. */
export async function commitAbandonedRoutineDeletes(
  backend: HeldDeleteBackend = ROUTINE_BACKEND,
  nowMs = Date.now()
): Promise<void> {
  const next = () =>
    readMarkers().find(marker => marker.holder !== thisWindow() && nowMs - marker.beat >= ABANDONED_AFTER_MS)

  const finish = async () => {
    for (let marker = next(); marker; marker = next()) {
      stampMarker(marker, Date.now())

      try {
        await removeIfListed(marker, backend)
      } catch (error) {
        notifyError(error, routinesCopy(currentRuntimeLocale()).deleteFailed(marker.name), { durationMs: 0 })
      }

      dropMarker(marker)
    }
  }

  if (!next()) {
    return
  }

  // The Webapp over plain HTTP has no locks: there the marker taken over is what keeps the others out.
  await (navigator.locks
    ? navigator.locks.request(`${MARKERS_KEY}.recovery`, { ifAvailable: true }, lock => (lock ? finish() : undefined))
    : finish())
}
