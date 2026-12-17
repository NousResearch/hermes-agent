import type { PetState } from '@/store/pet'

/**
 * VRMA clip layer (Path 2): state -> clip pools, sourced from Shapeweld's free
 * .vrma set (CC0, see apps/desktop/public/vrma/NOTICE.md). Pure and seeded so
 * the cycle order and dance rarity are testable; the renderer only plays what
 * this module hands back.
 *
 * User mapping (2026-12-16): idle cycles every idle + Happy from reactions
 * + dances/backflip as rare sporty punctuation; completed
 * (justCompleted -> 'wave') = Clap; error ('failed') = Facepalm; thinking
 * ('review') = Thinking; celebrate ('jump') = Happy; the rest improvised.
 */
export interface ClipPoolSpec {
  /** Cycled in order while the state is active (idle cycles through these). */
  loop: string[]
  /** Rare sporty punctuation, idle only, low probability per switch. */
  rare?: string[]
  /** One-shot states play once and clamp on the last frame. */
  oneShot?: boolean
}

export const IDLE_CYCLE_MIN_SECONDS = 6
export const IDLE_CYCLE_MAX_SECONDS = 12
export const RARE_DANCE_PROBABILITY = 0.08
// How long a rare one-shot (dance, Happy) holds its clamped end pose before the
// scheduler gracefully returns her to the idle cycle. Without this the clamp can
// freeze an extreme pose for a full cycle interval and the fade-away reads as a
// startled jump.
export const RARE_HOLD_SECONDS = 2

export const CLIP_POOLS: Record<PetState, ClipPoolSpec> = {
  idle: {
    loop: ['Male_Idle', 'Male_HappyIdle', 'Arms_Crossed_Idle', 'Catwalk_Idle'],
    rare: ['Happy', 'Male_Breakdance', 'Dance_Disco', 'Dance_Hip_Hop', 'samba_dancing', 'Bboy_Uprock', 'Backflip', 'Male_Run2Flip', 'Male_WaveDance']
  },
  // justCompleted -> 'wave': the completion state.
  wave: { loop: ['Clap'], oneShot: true },
  // toolRunning / busy: walking reads as "working".
  run: { loop: ['Standard_Walk'] },
  review: { loop: ['Thinking'] },
  // celebrate: the big reaction.
  jump: { loop: ['Happy'], oneShot: true },
  // error: the grope.
  failed: { loop: ['Facepalm'], oneShot: true },
  // awaitingInput: waving at the user while the turn waits on them.
  waiting: { loop: ['Wave', 'Wave_Both_Hands', 'Bow'] }
}

export function clipUrl(clipId: string): string {
  return `./vrma/${clipId}.vrma`
}

export interface ClipCue {
  clipId: string
  oneShot: boolean
}

/**
 * Cycle scheduler: idle rotates through its loop pool on a seeded cadence and
 * occasionally drops a rare dance; every other state plays its pool immediately.
 * Deterministic under the injected RNG.
 */
export function createClipScheduler(random: () => number) {
  let state: PetState | null = null
  let cycleIndex = 0
  let nextSwitchAt = 0
  let cue: ClipCue | null = null
  let lastCueId: string | null = null

  const switchAt = (elapsed: number): number =>
    elapsed + IDLE_CYCLE_MIN_SECONDS + random() * (IDLE_CYCLE_MAX_SECONDS - IDLE_CYCLE_MIN_SECONDS)

  return {
    setState(next: PetState, elapsed: number): void {
      if (next === state) {
        return
      }

      state = next
      cycleIndex = 0
      nextSwitchAt = elapsed + 0.5
    },

    /** Current cue for the active state; advances idle cycles as time passes. */
    update(elapsed: number): ClipCue | null {
      if (state === null) {
        return cue
      }

      const pool = CLIP_POOLS[state]

      if (pool.oneShot || pool.loop.length <= 1) {
        cue = { clipId: pool.loop[0], oneShot: pool.oneShot ?? false }

        return cue
      }

      if (elapsed >= nextSwitchAt) {
        const dances = pool.rare ?? []

        if (dances.length > 0 && random() < RARE_DANCE_PROBABILITY) {
          // Never the same rare twice in a row: a repeat reads as a stuck record
          // and hides behind the cue-change suppression in observers.
          const candidates = dances.length > 1 ? dances.filter(id => id !== lastCueId) : dances
          const picked = candidates[Math.floor(random() * candidates.length)]

          cue = { clipId: picked, oneShot: true }
          lastCueId = picked
          nextSwitchAt = elapsed + RARE_HOLD_SECONDS + random()
        } else {
          cue = { clipId: pool.loop[cycleIndex % pool.loop.length], oneShot: false }
          cycleIndex += 1
          lastCueId = cue.clipId
          nextSwitchAt = switchAt(elapsed)
        }
      }

      return cue
    }
  }
}