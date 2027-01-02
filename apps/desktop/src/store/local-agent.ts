import { atom } from 'nanostores'

import type {
  LocalAgentAction,
  LocalAgentBridge,
  LocalAgentState,
  LocalAgentStatus
} from '../../electron/local-agent/types'

export type { LocalAgentAutostart, LocalAgentState } from '../../electron/local-agent/types'

type Command = LocalAgentAction
export type LocalAgentJob = 'install' | 'remove' | 'repair'

/** Null until the main process has answered, and wherever this build cannot add an agent. */
export const $localAgent = atom<LocalAgentState | null>(null)
export const $localAgentPending = atom<Command | null>(null)
export const $localAgentUnread = atom(false)
/** The agent reads as ready but could not be opened. Outlasts a repair or removal that did not finish. */
export const $localAgentUnopened = atom(false)
/** The failure screen is asking whether to remove. That screen unmounts on every automatic retry. */
export const $localAgentAsking = atom(false)

const WORKING: ReadonlySet<LocalAgentStatus> = new Set(['downloading', 'installing', 'removing'])
const INSTALLED: ReadonlySet<LocalAgentStatus> = new Set(['damaged', 'ready'])

const SUCCEEDED: Record<LocalAgentJob, (state: LocalAgentState) => boolean> = {
  install: state => state.status === 'ready' && !state.error,
  // A cancelled repair ends ready too, without having installed anything.
  repair: state => state.status === 'ready' && !state.error && reachedInstall,
  remove: state => !INSTALLED.has(state.status) && !state.error
}

let bound: LocalAgentBridge | undefined
let unbind: () => void = () => undefined
let reading: null | Promise<void> = null
let events = 0
let reachedInstall = false

export const localAgentBridge = (): LocalAgentBridge | undefined => window.hermesDesktop?.localAgent

export const isLocalAgentInstalled = (state: LocalAgentState | null): boolean =>
  Boolean(state && INSTALLED.has(state.status))

export const isLocalAgentWorking = (state: LocalAgentState): boolean => WORKING.has(state.status)

const sameState = (a: LocalAgentState | null, b: LocalAgentState) =>
  a !== null && (Object.keys(b) as (keyof LocalAgentState)[]).every(key => a[key] === b[key])

function publish(state: LocalAgentState): void {
  $localAgentUnread.set(false)
  reachedInstall ||= state.status === 'installing'

  const replaced = $localAgent.get()?.status === 'installing' && state.status === 'ready' && !state.error
  const gone = !isLocalAgentWorking(state) && !isLocalAgentInstalled(state)

  if (!isLocalAgentInstalled(state)) {
    $localAgentAsking.set(false)
  }

  if (replaced || gone) {
    $localAgentUnopened.set(false)
  }

  if (!sameState($localAgent.get(), state)) {
    $localAgent.set(state)
  }
}

async function read(bridge: LocalAgentBridge): Promise<void> {
  const before = events

  try {
    const state = await bridge.act('state')

    if (bound === bridge && events === before) {
      publish(state)
    }
  } catch (error) {
    console.warn('[local-agent] Could not read its state', error)

    if (bound === bridge && !$localAgent.get()) {
      $localAgentUnread.set(true)
    }
  }
}

/** Follows the agent for the rest of this window's life, so a download is tracked with no card shown. */
export function followLocalAgent(): void {
  const bridge = localAgentBridge()

  if (!bridge) {
    return
  }

  if (!bound) {
    bound = bridge
    unbind = bridge.onChanged(state => {
      events += 1
      publish(state)
    })
  }

  const known = $localAgent.get()

  if ((!known || (!isLocalAgentWorking(known) && !known.error)) && !reading) {
    const current = read(bridge).finally(() => {
      if (reading === current) {
        reading = null
      }
    })
    reading = current
  }
}

async function settle(bridge: LocalAgentBridge, state: LocalAgentState, before: number): Promise<void> {
  if (bound !== bridge) {
    return
  }

  if (events === before) {
    publish(state)
  } else if (!sameState($localAgent.get(), state)) {
    // Neither the reply nor the event that overtook it is known to be newer.
    await read(bridge)
  }
}

/** Runs one command. Resolves to the state afterwards, or null when it could not run. */
export async function runLocalAgent(command: Command): Promise<LocalAgentState | null> {
  const bridge = bound

  if (!bridge || $localAgentPending.get()) {
    return null
  }

  const before = events
  $localAgentPending.set(command)

  try {
    await settle(bridge, await bridge.act(command), before)

    return $localAgent.get()
  } catch (error) {
    const state = $localAgent.get()

    if (state && bound === bridge) {
      publish({ ...state, detail: error instanceof Error ? error.message : String(error), error: 'failed' })
    }

    return null
  } finally {
    if (bound === bridge) {
      $localAgentPending.set(null)
    }
  }
}

/** Starts an install or removal and calls `onDone` once if it succeeds. The returned function stops
 *  waiting without stopping the work. */
export function awaitLocalAgent(job: LocalAgentJob, onDone: () => void): () => void {
  let waiting = true
  let answered = false
  reachedInstall = false
  let stop: () => void = () => undefined

  const finish = (done: boolean) => {
    stop()

    if (done) {
      onDone()
    }
  }

  const check = (state: LocalAgentState | null) => {
    if (!waiting || !state || isLocalAgentWorking(state)) {
      return
    }

    if (SUCCEEDED[job](state)) {
      finish(true)
    } else if (answered) {
      finish(false)
    }
  }

  const off = $localAgent.listen(check)
  stop = () => {
    waiting = false
    off()
  }

  void runLocalAgent(job).then(state => {
    answered = true

    if (state) {
      check($localAgent.get())
    } else {
      stop()
    }
  })

  return stop
}

export function _resetLocalAgentForTests(): void {
  unbind()
  unbind = () => undefined
  bound = undefined
  reading = null
  $localAgent.set(null)
  $localAgentPending.set(null)
  $localAgentUnread.set(false)
  $localAgentUnopened.set(false)
  $localAgentAsking.set(false)
}
