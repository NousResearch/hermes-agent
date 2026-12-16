import { atom } from 'nanostores'

/**
 * Registry of side questions asked through `/pet ask`.
 *
 * `/pet ask` rides the same gateway RPC as `/btw` (`prompt.btw`): the question
 * is answered from a snapshot of the live conversation and the answer arrives
 * later as a `btw.complete` event on the originating session. A task id noted
 * here marks that event as "the pet should say this out loud" — the
 * gateway-event handler echoes the answer into the pet's speech bubble
 * (store/pet-plugin-messages) and consumes the id. A plain `/btw` answer
 * stays transcript-only.
 */

/** An answer that never lands (session closed, gateway restart) must not leak: keep the newest few. */
export const PET_ASK_MAX_PENDING = 8

/** Bubble presentation for a pet-ask answer: a side-question answer is a sentence or two, so it gets more room than a plugin's 120-char line, and long enough to finish reading before it retires. */
export const PET_ASK_BUBBLE_MAX_CHARS = 280
export const PET_ASK_BUBBLE_TTL_MS = 15_000

const $petAskTasks = atom<readonly string[]>([])

/** Mark a btw task id as a pet ask (called when `prompt.btw` accepts the question). */
export function notePetAsk(taskId: string): void {
  const id = taskId.trim()

  if (!id) {
    return
  }

  $petAskTasks.set([...$petAskTasks.get().filter(t => t !== id), id].slice(-PET_ASK_MAX_PENDING))
}

/** Consume a task id: true exactly once per noted id, so the bubble echo fires on the first completion only. */
export function takePetAsk(taskId: string): boolean {
  const id = taskId.trim()
  const pending = $petAskTasks.get()

  if (!id || !pending.includes(id)) {
    return false
  }

  $petAskTasks.set(pending.filter(t => t !== id))

  return true
}

/** Test seam: drop every pending id. */
export function resetPetAsks(): void {
  $petAskTasks.set([])
}