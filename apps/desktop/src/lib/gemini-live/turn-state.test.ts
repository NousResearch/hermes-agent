import { describe, expect, it, vi } from 'vitest'

import {
  GeminiTurnState,
  RESULT_MODEL_QUIET_MS,
  RESULT_USER_QUIET_MS,
  SUPPRESSION_TIMEOUT_MS,
  WORKING_CAP_MS
} from './turn-state'

function setup() {
  const clock = { t: 100_000 }
  const onWorkingChange = vi.fn()
  const state = new GeminiTurnState({ now: () => clock.t, onWorkingChange })

  return { clock, onWorkingChange, state }
}

describe('GeminiTurnState', () => {
  it('resets working, paused, suppressing and active on setupComplete', () => {
    const { onWorkingChange, state } = setup()

    state.onInteractionStatus('IN_PROGRESS')
    state.onAudio()
    state.onTurnComplete()
    state.interrupt()
    state.onSetupComplete()

    expect(state.modelWorking).toBe(false)
    expect(state.pausedReply).toBe(false)
    expect(state.suppressing).toBe(false)
    expect(state.modelTurnActive).toBe(false)
    expect(onWorkingChange).toHaveBeenLastCalledWith(false)
  })

  it('pauses a turnComplete that arrives while working, keeping working until IDLE', () => {
    const { onWorkingChange, state } = setup()

    state.onAudio()
    state.onInteractionStatus('IN_PROGRESS')

    expect(state.onTurnComplete()).toBe('paused')
    expect(state.pausedReply).toBe(true)
    expect(state.modelWorking).toBe(true)
    expect(state.modelTurnActive).toBe(false)
    expect(onWorkingChange).toHaveBeenCalledTimes(1)
    expect(onWorkingChange).toHaveBeenCalledWith(true)
  })

  it('clears working and the paused reply on IDLE and reports it', () => {
    const { clock, onWorkingChange, state } = setup()

    state.onInteractionStatus('IN_PROGRESS')
    state.onTurnComplete()
    clock.t += 10
    state.onInteractionStatus('IDLE')

    expect(state.modelWorking).toBe(false)
    expect(state.pausedReply).toBe(false)
    expect(state.lastModelTurnEndAt).toBe(clock.t)
    expect(onWorkingChange).toHaveBeenLastCalledWith(false)
  })

  it('does not notify when the working flag does not change', () => {
    const { onWorkingChange, state } = setup()

    state.onInteractionStatus('IDLE')
    state.onInteractionStatus('IN_PROGRESS')
    state.onInteractionStatus('IN_PROGRESS')

    expect(onWorkingChange).toHaveBeenCalledTimes(1)
  })

  it('settles a turnComplete that arrives while not working', () => {
    const { clock, state } = setup()

    state.onAudio()

    expect(state.onTurnComplete()).toBe('settled')
    expect(state.pausedReply).toBe(false)
    expect(state.modelTurnActive).toBe(false)
    expect(state.lastModelTurnEndAt).toBe(clock.t)
  })

  it('bumps the generation on interrupted and clears active, paused and suppressing', () => {
    const { state } = setup()

    state.onInteractionStatus('IN_PROGRESS')
    state.onAudio()
    state.onTurnComplete()
    state.onAudio()
    state.interrupt()

    const before = state.turnGeneration

    state.onInterrupted()

    expect(state.turnGeneration).toBe(before + 1)
    expect(state.modelTurnActive).toBe(false)
    expect(state.pausedReply).toBe(false)
    expect(state.suppressing).toBe(false)
  })

  it('suppresses the rest of an active turn after a manual interrupt', () => {
    const { state } = setup()

    state.onAudio()

    const before = state.turnGeneration

    state.interrupt()

    expect(state.turnGeneration).toBe(before + 1)
    expect(state.suppressing).toBe(true)
    expect(state.onAudio()).toBe(false)
  })

  it('does not suppress when the interrupt only cuts trailing playback', () => {
    const { state } = setup()

    state.onAudio()
    state.onTurnComplete()
    state.interrupt()

    expect(state.suppressing).toBe(false)
    expect(state.onAudio()).toBe(true)
  })

  it.each([
    ['a user transcript', (s: GeminiTurnState) => s.onUserTranscript()],
    ['turnComplete', (s: GeminiTurnState) => s.onTurnComplete()],
    ['interrupted', (s: GeminiTurnState) => s.onInterrupted()]
  ])('clears suppression on %s', (_name, clear) => {
    const { state } = setup()

    state.onAudio()
    state.interrupt()
    clear(state)

    expect(state.suppressing).toBe(false)
  })

  it('clears suppression after the timeout without audio, and each dropped chunk extends it', () => {
    const { clock, state } = setup()

    state.onAudio()
    state.interrupt()
    clock.t += SUPPRESSION_TIMEOUT_MS - 1
    state.tick()

    expect(state.suppressing).toBe(true)

    state.onAudio()
    clock.t += SUPPRESSION_TIMEOUT_MS - 1
    state.tick()

    expect(state.suppressing).toBe(true)

    clock.t += 1
    state.tick()

    expect(state.suppressing).toBe(false)
  })

  it('ends the swallowed turn when suppression times out, and reopens idle after the model quiet window', () => {
    const { clock, state } = setup()

    state.onAudio()
    state.interrupt()
    clock.t += SUPPRESSION_TIMEOUT_MS
    state.tick()

    expect(state.suppressing).toBe(false)
    expect(state.modelTurnActive).toBe(false)
    expect(state.lastModelTurnEndAt).toBe(clock.t)

    // The user spoke long ago, so only the model quiet window gates delivery.
    clock.t += RESULT_MODEL_QUIET_MS - 1
    expect(state.idle(false)).toBe(false)

    clock.t += 1
    expect(state.idle(false)).toBe(true)
  })

  it('ends the swallowed turn on a post-interrupt user transcript, and reopens idle after the user quiet window', () => {
    const { clock, state } = setup()

    state.onAudio()
    state.interrupt()
    state.onUserTranscript()

    expect(state.suppressing).toBe(false)
    expect(state.modelTurnActive).toBe(false)

    clock.t += RESULT_USER_QUIET_MS - 1
    expect(state.idle(false)).toBe(false)

    clock.t += 1
    expect(state.idle(false)).toBe(true)
  })

  it('keeps working through a suppression timeout and holds idle until work ends', () => {
    const { clock, state } = setup()

    state.onInteractionStatus('IN_PROGRESS')
    state.onAudio()
    state.interrupt()
    clock.t += SUPPRESSION_TIMEOUT_MS
    state.tick()

    expect(state.modelWorking).toBe(true)
    expect(state.modelTurnActive).toBe(false)
    expect(state.idle(false)).toBe(false)
  })

  it('does not end an unsuppressed model turn on a user transcript', () => {
    const { state } = setup()

    state.onAudio()
    state.onUserTranscript()

    expect(state.modelTurnActive).toBe(true)
  })

  it('force-clears a stuck working flag after the cap', () => {
    const { clock, onWorkingChange, state } = setup()

    state.onInteractionStatus('IN_PROGRESS')
    state.onTurnComplete()
    clock.t += WORKING_CAP_MS - 1
    state.tick()

    expect(state.modelWorking).toBe(true)

    clock.t += 1
    state.tick()

    expect(state.modelWorking).toBe(false)
    expect(state.pausedReply).toBe(false)
    expect(onWorkingChange).toHaveBeenLastCalledWith(false)
    expect(state.lastModelTurnEndAt).toBe(clock.t)
  })

  it('counts output transcript as model activity without ever dropping it', () => {
    const { state } = setup()

    state.onOutputTranscript()

    expect(state.modelTurnActive).toBe(true)
    expect(state.idle(false)).toBe(false)
  })

  describe('commit order', () => {
    it('shows the final paused-end state to idle() inside onWorkingChange', () => {
      const clock = { t: 100_000 }
      const seen: boolean[] = []
      let state!: GeminiTurnState

      state = new GeminiTurnState({
        now: () => clock.t,
        onWorkingChange: working => {
          if (!working) {
            clock.t += RESULT_MODEL_QUIET_MS + RESULT_USER_QUIET_MS
            seen.push(state.idle(false), state.pausedReply)
          }
        }
      })

      state.onAudio()
      state.onInteractionStatus('IN_PROGRESS')
      state.onTurnComplete()
      state.onInteractionStatus('IDLE')

      // modelTurnEndAt was committed before the callback, so the quiet window is measured from it.
      expect(seen).toEqual([true, false])
    })

    it('reports the active-to-inactive edge once per turn', () => {
      const clock = { t: 0 }
      const onActiveChange = vi.fn()
      const state = new GeminiTurnState({ now: () => clock.t, onActiveChange })

      state.onAudio()
      state.onAudio()
      state.onTurnComplete()

      expect(onActiveChange.mock.calls).toEqual([[true], [false]])
    })
  })

  describe('freeze watchdog', () => {
    it('settles a stale active turn so queued results can deliver', () => {
      const { clock, state } = setup()
      state.onAudio()
      state.onInteractionStatus('IN_PROGRESS')
      clock.t += WORKING_CAP_MS
      state.tick()

      expect(state.modelTurnActive).toBe(false)
      expect(state.modelWorking).toBe(false)
      expect(state.pausedReply).toBe(false)

      clock.t += RESULT_USER_QUIET_MS
      expect(state.idle(false)).toBe(true)
    })
  })

  describe('idle', () => {
    it('is true on a fresh session', () => {
      expect(setup().state.idle(false)).toBe(true)
    })

    it('needs both quiet windows and no playback', () => {
      const { clock, state } = setup()

      state.onUserTranscript()
      state.onAudio()
      state.onTurnComplete()

      expect(state.idle(false)).toBe(false)

      clock.t += RESULT_MODEL_QUIET_MS

      // Model window elapsed but the user spoke less than 2 s ago.
      expect(state.idle(false)).toBe(false)

      clock.t += RESULT_USER_QUIET_MS - RESULT_MODEL_QUIET_MS

      expect(state.idle(true)).toBe(false)
      expect(state.idle(false)).toBe(true)
    })

    it('is false while the model is active or working', () => {
      const { state } = setup()

      state.onAudio()

      expect(state.idle(false)).toBe(false)

      state.onTurnComplete()
      state.onInteractionStatus('IN_PROGRESS')

      expect(state.idle(false)).toBe(false)
    })

    it('waits for the model quiet window after the last turn ends', () => {
      const { clock, state } = setup()

      state.onAudio()
      state.onTurnComplete()
      clock.t += RESULT_MODEL_QUIET_MS - 1

      expect(state.idle(false)).toBe(false)

      clock.t += 1

      expect(state.idle(false)).toBe(true)
    })
  })
})
