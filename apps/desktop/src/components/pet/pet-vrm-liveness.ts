import type { PetState } from '@/store/pet'

import { addVrmPose, flipArmRotationZ, type PetGaze, STATE_LIVENESS_INTENSITY } from './pet-vrm-animation'
import type { VrmPetBone, VrmPetPose } from './pet-vrm-pose'

/**
 * Procedural "liveness" layer for the VRM pet.
 *
 * The approach (not the implementation) follows Mate-Engine's avatar handlers:
 * she never holds one pose — a scheduler rotates a gallery of behaviors at
 * randomized intervals with overlapping crossfades, layered over continuous
 * multi-frequency oscillation. Everything here is additive on top of the state
 * pose, bounded, and driven by injected randomness so tests can seed it
 * deterministically.
 *
 * Two pools (see C:\dev\HermesAgentDevelopment\mate-engine-anim-insights.md):
 * - AMBIENT: the "natural background moves" — frequent, low-stakes, available
 *   whenever the state is calm enough (look/glance/tilt/sway/fidget...).
 * - SPECIAL: the bold punctuation — root sway turns, hand waves, shrugs,
 *   poses, grooves. Own scheduler, own cadence, longer gaps, only fires in
 *   high-intensity states (idle/waiting). Suppressed with everything else
 *   during gesture states, with no backlog.
 *
 * Amplitudes/frequencies are informed by parsing 44 Mate-Engine idle clips
 * (0.07-1.07 Hz motion, 2.5-13s clip lengths, body leads head by ~0.5s).
 * Arm/hand z deltas use the pre-flip POSES convention; the engine flips them
 * with the rig's actual arm directions. Leg/shoulder z signs follow the same
 * mirrored convention but are NOT rig-flipped (unknown axes until first visual
 * check — tune LEG_SHRUG_SIGNS below if a shrug looks inverted).
 */

export function createSeededRandom(seed: number): () => number {
  let state = seed >>> 0

  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value))
}

function smoothstep(value: number): number {
  const amount = clamp01(value)

  return amount * amount * (3 - 2 * amount)
}

/** Ramps in over the first 30%, holds, ramps out over the last 35%. */
function envelope(progress: number): number {
  return smoothstep(clamp01(progress / 0.3)) * smoothstep(clamp01((1 - progress) / 0.35))
}

const pulse = (progress: number): number => Math.sin(Math.PI * 2 * progress)

interface BehaviorContribution {
  pose?: VrmPetPose
  gaze?: PetGaze
}

interface BehaviorSpec {
  id: string
  mirrored: boolean
  minDuration: number
  maxDuration: number
  contribute(progress: number, env: number, side: number): BehaviorContribution
}

// The ambient gallery: frequent, gentle background motion. Durations follow
// Mate-Engine idle clip lengths (2.5-13s, median ~5s); gaps keep the rotating
// gallery rhythm (~4-5s between triggers, as validated by the probe).
const AMBIENT_BEHAVIORS: BehaviorSpec[] = [
  {
    id: 'look',
    mirrored: true,
    minDuration: 1.8,
    maxDuration: 3.4,
    contribute: (_progress, env, side) => ({
      pose: { head: { x: 0, y: 0.42 * side * env, z: 0 } },
      gaze: { x: 0.7 * side * env, y: 0 }
    })
  },
  {
    id: 'glance',
    mirrored: true,
    minDuration: 1.4,
    maxDuration: 2.8,
    contribute: (_progress, env, side) => ({
      pose: { head: { x: 0.25 * side * env, y: 0, z: 0 } },
      gaze: { x: 0, y: 0.6 * side * env }
    })
  },
  {
    id: 'tilt',
    mirrored: true,
    minDuration: 1.6,
    maxDuration: 3.0,
    contribute: (_progress, env, side) => ({
      pose: { head: { x: 0, y: 0, z: 0.18 * side * env } },
      gaze: undefined
    })
  },
  {
    id: 'turn',
    mirrored: true,
    minDuration: 2.0,
    maxDuration: 3.6,
    contribute: (_progress, env, side) => ({
      pose: {
        hips: { x: 0, y: 0.1 * side * env, z: 0 },
        spine: { x: 0, y: 0.09 * side * env, z: 0 },
        head: { x: 0, y: 0.2 * side * env, z: 0 }
      },
      gaze: { x: 0.35 * side * env, y: 0 }
    })
  },
  {
    id: 'sway',
    mirrored: true,
    minDuration: 2.2,
    maxDuration: 3.8,
    contribute: (_progress, env, side) => ({
      pose: {
        // GROUNDING RULE: no hips x/z — the lean lives on the spine so the
        // legs hang vertical and the feet stay on the ground plane.
        spine: { x: 0, y: 0, z: 0.15 * side * env },
        head: { x: 0, y: 0, z: 0.05 * side * env }
      },
      gaze: undefined
    })
  },
  {
    id: 'nod',
    mirrored: false,
    minDuration: 0.8,
    maxDuration: 1.3,
    contribute: (progress, env) => ({
      pose: { head: { x: 0.11 * pulse(progress) * env, y: 0, z: 0 } },
      gaze: undefined
    })
  },
  {
    id: 'stretch',
    mirrored: false,
    minDuration: 1.6,
    maxDuration: 2.8,
    contribute: (_progress, env) => ({
      pose: {
        chest: { x: -0.05 * env, y: 0, z: 0 },
        leftUpperArm: { x: 0, y: 0, z: 0.3 * env },
        rightUpperArm: { x: 0, y: 0, z: -0.3 * env }
      },
      gaze: undefined
    })
  },
  {
    id: 'bounce',
    mirrored: false,
    minDuration: 0.7,
    maxDuration: 1.1,
    contribute: (progress, env) => ({
      pose: {
        // GROUNDING RULE: bounce is a torso pitch, not a hips pitch — hips
        // rotation would swing the feet off the ground plane.
        spine: { x: -0.13 * pulse(progress) * env, y: 0, z: 0 }
      },
      gaze: undefined
    })
  },
  {
    id: 'lookAway',
    mirrored: true,
    minDuration: 2.5,
    maxDuration: 4.5,
    contribute: (_progress, env, side) => ({
      pose: { head: { x: 0, y: 0.3 * side * env, z: 0 } },
      gaze: { x: 0.85 * side * env, y: 0 }
    })
  },
  {
    id: 'fidget',
    mirrored: false,
    minDuration: 0.8,
    maxDuration: 1.3,
    contribute: (progress, env) => ({
      pose: {
        leftUpperArm: { x: 0, y: 0, z: 0.12 * pulse(progress) * env },
        rightUpperArm: { x: 0, y: 0, z: -0.12 * pulse(progress) * env }
      },
      gaze: undefined
    })
  },
  {
    // Mate-Engine moves hands in 15-17 of 18 idle clips — her most animated
    // area after the head. A slow two-beat hand rotation reads as "alive".
    id: 'handFidget',
    mirrored: false,
    minDuration: 1.0,
    maxDuration: 2.0,
    contribute: (progress, env) => ({
      pose: {
        leftHand: { x: 0, y: 0, z: 0.1 * pulse(progress) * env },
        rightHand: { x: 0, y: 0, z: -0.1 * pulse(progress) * env }
      },
      gaze: undefined
    })
  },
  {
    // Subtle weight shift through the legs (Mate-Engine: upper legs move in
    // 16-18 idle clips). Kept tiny on purpose: without IK, ANY leg rotation
    // swings the foot in an arc — at 0.03 rad the lift is ~2-3cm, sub-perceptual
    // at pet scale, while keeping the legs from reading as frozen mannequin.
    id: 'legShift',
    mirrored: true,
    minDuration: 2.4,
    maxDuration: 4.0,
    contribute: (_progress, env, side) => ({
      pose: {
        leftUpperLeg: { x: 0, y: 0, z: 0.03 * side * env },
        rightUpperLeg: { x: 0, y: 0, z: -0.03 * side * env }
      },
      gaze: undefined
    })
  },
  // --- Hand postures: humans never hold a symmetric mannequin stretch. ---
  // Mate-Engine's she is constantly active with her hands (folded across the
  // chest, crossed behind the back, clasped in front). Per the user these are
  // baseline behavior, NOT specials — so they live in the ambient pool and
  // rotate through the gallery like everything else.
  // RIG AXIS MAP (probed against Vivi, see mate-engine-anim-insights.md
  ]

// Hand postures are the BASELINE, not gallery punctuation: the user wants her
// always doing something with her hands ("more positions with hands ahead of
// the chest or behind the back"), holding each position (the pause at the end
// position), then crossfading to the next. The director below is a continuous
// state machine over a weighted gallery; the uniform ambient pool no longer
// carries hand postures at all.
// RIG AXIS MAP (probed, Finding 10): arm bones' local X is the bone's long
// axis = twist = invisible on symmetric limbs. Elbow flexion (sagittal,
// forearm forward) = lower-arm rotation.y; shoulder flexion (arm swings
// forward) = upper-arm rotation.y; abduction (raise) = upper-arm rotation.z.
// SIGN MAP (user eyes, 2026-12-16): the model faces -Z in the app world, so
// forward elbow flexion = leftLowerArm y NEGATIVE / right POSITIVE (mirror).
interface HandPostureSpec {
  id: string
  weight: number
  minDuration: number
  maxDuration: number
  rotations: (env: number) => VrmPetPose
}

const HAND_POSTURES: HandPostureSpec[] = [
  {
    id: 'armsFolded',
    weight: 3,
    minDuration: 4,
    maxDuration: 7,
    rotations: env => ({
      leftUpperArm: { x: 0.7 * env, y: -0.35 * env, z: 0.1 * env },
      rightUpperArm: { x: -0.7 * env, y: 0.35 * env, z: -0.1 * env },
      leftLowerArm: { x: 0, y: -1.5 * env, z: 0 },
      rightLowerArm: { x: 0, y: 1.5 * env, z: 0 },
      leftHand: { x: 0, y: 0, z: 0.3 * env },
      rightHand: { x: 0, y: 0, z: -0.3 * env }
    })
  },
  {
    id: 'handsBehindBack',
    weight: 2.5,
    minDuration: 3.5,
    maxDuration: 6,
    rotations: env => ({
      leftUpperArm: { x: 0, y: -0.3 * env, z: 0.12 * env },
      rightUpperArm: { x: 0, y: 0.3 * env, z: -0.12 * env },
      leftLowerArm: { x: 0, y: 1.2 * env, z: 0 },
      rightLowerArm: { x: 0, y: -1.2 * env, z: 0 },
      leftHand: { x: 0, y: 0, z: 0.2 * env },
      rightHand: { x: 0, y: 0, z: -0.2 * env }
    })
  },
  {
    id: 'handsClasped',
    weight: 2.5,
    minDuration: 3.5,
    maxDuration: 6,
    rotations: env => ({
      leftUpperArm: { x: 0, y: -0.2 * env, z: 0.18 * env },
      rightUpperArm: { x: 0, y: 0.2 * env, z: -0.18 * env },
      leftLowerArm: { x: 0, y: -1.5 * env, z: 0 },
      rightLowerArm: { x: 0, y: 1.5 * env, z: 0 },
      leftHand: { x: 0, y: 0.25 * env, z: 0.35 * env },
      rightHand: { x: 0, y: -0.25 * env, z: -0.35 * env }
    })
  },
  {
    id: 'handsTogether',
    weight: 2,
    minDuration: 3,
    maxDuration: 6,
    rotations: env => ({
      // Forearms forward at belly height, hands meeting at the center line.
      leftUpperArm: { x: 0, y: -0.15 * env, z: 0.1 * env },
      rightUpperArm: { x: 0, y: 0.15 * env, z: -0.1 * env },
      leftLowerArm: { x: 0, y: -1.2 * env, z: 0 },
      rightLowerArm: { x: 0, y: 1.2 * env, z: 0 },
      leftHand: { x: 0, y: 0, z: 0.2 * env },
      rightHand: { x: 0, y: 0, z: -0.2 * env }
    })
  },
  {
    id: 'rest',
    weight: 1,
    minDuration: 2,
    maxDuration: 4,
    rotations: () => ({})
  }
]

const HAND_POSTURE_FADE_SECONDS = 0.8
const lerp = (from: number, to: number, amount: number): number => from + (to - from) * amount

/** Weighted pick that never repeats the current posture twice in a row. */
function pickHandPosture(random: () => number, excludeId: string | null): HandPostureSpec {
  const pool = HAND_POSTURES.filter(spec => spec.id !== excludeId)
  const total = pool.reduce((sum, spec) => sum + spec.weight, 0)
  let roll = random() * total

  for (const spec of pool) {
    roll -= spec.weight

    if (roll <= 0) {
      return spec
    }
  }

  return pool[pool.length - 1]
}

/** Per-bone lerp between two posture poses (missing bones read as zero). */
function blendPostures(a: VrmPetPose | null, b: VrmPetPose, blend: number): VrmPetPose {
  const out: VrmPetPose = {}
  const names = new Set<string>([...Object.keys(a ?? {}), ...Object.keys(b)])

  for (const name of names) {
    const bone = name as VrmPetBone
    const av = (a ?? {})[bone]
    const bv = b[bone]

    if (!av && !bv) {
      continue
    }

    out[bone] = {
      x: lerp(av?.x ?? 0, bv?.x ?? 0, blend),
      y: lerp(av?.y ?? 0, bv?.y ?? 0, blend),
      z: lerp(av?.z ?? 0, bv?.z ?? 0, blend)
    }
  }

  return out
}

/**
 * Continuous hand-posture director: always in a posture, holds it (the pause
 * at the end position), crossfades over HAND_POSTURE_FADE_SECONDS, weighted
 * gallery so ahead-of-chest / behind-back dominate and the symmetric rest is
 * the rare exception. Deterministic under the injected RNG.
 */
function createHandPostureDirector(random: () => number) {
  let current = pickHandPosture(random, null)
  let previous: HandPostureSpec | null = null
  let switchAt = 0
  let nextSwitchAt = 1 + random() * 2
  let suppressed = false
  let blend = 1

  return {
    update(elapsed: number, intensity: number): void {
      if (intensity < AMBIENT_MIN_INTENSITY) {
        suppressed = true

        return
      }

      if (suppressed) {
        suppressed = false
        current = pickHandPosture(random, null)
        previous = null
        switchAt = elapsed
        nextSwitchAt = elapsed + 1
      }

      if (elapsed >= nextSwitchAt) {
        previous = current
        current = pickHandPosture(random, current.id)
        switchAt = elapsed
        nextSwitchAt = elapsed + current.minDuration + random() * (current.maxDuration - current.minDuration)
      }

      blend = clamp01((elapsed - switchAt) / HAND_POSTURE_FADE_SECONDS)
    },

    pose(): VrmPetPose {
      if (suppressed) {
        return {}
      }

      return blendPostures(previous ? previous.rotations(1) : null, current.rotations(1), blend)
    },

    currentId(): string {
      return current.id
    },

    ids(): string[] {
      return suppressed ? [] : [current.id]
    }
  }
}
// The special pool: bold punctuation, mixed into the ambient loop with extra
// dwell time. Only fires in high-intensity states; one at a time; long gaps.
const SPECIAL_BEHAVIORS: BehaviorSpec[] = [
  {
    // The signature Mate-Engine move: a slow, large root yaw sway. Her 18 idle
    // clips oscillate the root quaternion (net rotation zero, path 44-282 deg);
    // this is the ambient-scale version of that. Head trails the body by ~1 rad
    // of phase (data: root->head lag +0.47s over ~3s clips).
    id: 'swayTurn',
    mirrored: true,
    minDuration: 2.8,
    maxDuration: 4.6,
    contribute: (progress, env, side) => ({
      pose: {
        hips: { x: 0, y: 0.45 * pulse(progress) * side * env, z: 0 },
        spine: { x: 0, y: 0.28 * pulse(progress) * side * env, z: 0 },
        head: { x: 0, y: 0.35 * Math.sin(Math.PI * 4 * progress - 1) * side * env, z: 0 }
      },
      gaze: undefined
    })
  },
  {
    // A wave with whichever hand the mirror picks — hands are her signature.
    id: 'handWave',
    mirrored: true,
    minDuration: 1.6,
    maxDuration: 2.6,
    contribute: (progress, env, side) => {
      const wave = Math.sin(progress * Math.PI * 6) * env
      const pose: VrmPetPose =
        side > 0
          ? { rightHand: { x: 0, y: 0, z: 0.45 * wave }, rightUpperArm: { x: 0, y: 0, z: -0.1 * wave } }
          : { leftHand: { x: 0, y: 0, z: 0.45 * wave }, leftUpperArm: { x: 0, y: 0, z: 0.1 * wave } }

      return { pose, gaze: undefined }
    }
  },
  {
    // Shoulders move in 14-17 of her idle clips. A shrug is symmetric; z signs
    // follow the mirrored arm convention — invert if a rig shrugs downward.
    id: 'shrug',
    mirrored: false,
    minDuration: 1.2,
    maxDuration: 2.2,
    contribute: (_progress, env) => ({
      pose: {
        leftShoulder: { x: 0, y: 0, z: 0.3 * env },
        rightShoulder: { x: 0, y: 0, z: -0.3 * env },
        head: { x: 0, y: 0, z: 0.1 * env }
      },
      gaze: undefined
    })
  },
  {
    // A held "pose": lean + head tilt + one arm lifted, gaze drifting away.
    // The envelope's hold plateau makes this read as a deliberate stance.
    id: 'pose',
    mirrored: true,
    minDuration: 2.5,
    maxDuration: 4.5,
    contribute: (_progress, env, side) => ({
      pose: {
        // GROUNDING RULE: no hips x/z — the stance lean rides the spine.
        spine: { x: 0, y: 0, z: 0.25 * side * env },
        head: { x: 0.08 * env, y: 0.15 * side * env, z: -0.15 * side * env },
        ...(side > 0
          ? { leftUpperArm: { x: 0, y: 0, z: 0.25 * env } }
          : { rightUpperArm: { x: 0, y: 0, z: -0.25 * env } })
      },
      gaze: undefined
    })
  },
  {
    // A gentle two-beat groove: root sway + counter-swinging arms + small
    // bounce. Deliberately NOT a dance (per the user) — it reads as "she's
    // feeling something", the way Mate-Engine's idle clips constantly move.
    id: 'groove',
    mirrored: false,
    minDuration: 3.5,
    maxDuration: 5.5,
    contribute: (progress, env) => {
      const twoBeat = Math.sin(Math.PI * 4 * progress)

      return {
        pose: {
          // GROUNDING RULE: hips yaw-only; the bounce pitch rides the spine.
          hips: { x: 0, y: 0.3 * twoBeat * env, z: 0 },
          spine: { x: -0.06 * pulse(progress) * env, y: 0, z: 0 },
          leftUpperArm: { x: 0, y: 0, z: 0.15 * twoBeat * env },
          rightUpperArm: { x: 0, y: 0, z: -0.15 * twoBeat * env }
        },
        gaze: undefined
      }
    }
  }
]

export interface PetLivenessFrame {
  pose: VrmPetPose
  gazeBias: PetGaze
}

export interface PetLivenessOptions {
  random?: () => number
}

export interface ArmSigns {
  left: number
  right: number
}

const AMBIENT_MIN_INTENSITY = 0.35
const AMBIENT_MAX_CONCURRENT = 2
const AMBIENT_INITIAL_DELAY_SECONDS = 4
const AMBIENT_MIN_GAP_SECONDS = 1
const AMBIENT_MAX_GAP_SECONDS = 4
// Specials mix into every state where she is not mid-gesture (idle 1.0,
// waiting 0.85, review 0.65, run 0.45 all clear this bar); gesture states
// (wave/jump/failed at 0.15/0.1) stay clean so the gesture reads. Per the
// user's spec: specials are natural behavior mixed into the loop, NOT a state
// semaphore — so the bar is "calm enough", not "idle only".
const SPECIAL_MIN_INTENSITY = 0.4
const SPECIAL_MAX_CONCURRENT = 1
const SPECIAL_INITIAL_DELAY_SECONDS = 7
const SPECIAL_MIN_GAP_SECONDS = 6
const SPECIAL_MAX_GAP_SECONDS = 14

interface ActiveBehavior {
  spec: BehaviorSpec
  side: number
  startedAt: number
  duration: number
}

interface PoolOptions {
  behaviors: BehaviorSpec[]
  minIntensity: number
  maxConcurrent: number
  initialDelay: number
  minGap: number
  maxGap: number
}

/**
 * One scheduling pool: fires behaviors when intensity allows, never backlogs
 * (suppression clears the pool and re-arms the timer on resume), never repeats
 * the same behavior twice in a row. Deterministic under the injected RNG.
 */
function createPool(options: PoolOptions, random: () => number) {
  let lastBehaviorId: string | null = null
  let nextAt = options.initialDelay * random()
  let wasSuppressed = false
  const active: ActiveBehavior[] = []

  return {
    update(elapsed: number, intensity: number): void {
      const allowed = intensity >= options.minIntensity

      if (!allowed) {
        active.length = 0
        wasSuppressed = true

        return
      }

      if (wasSuppressed) {
        wasSuppressed = false
        nextAt = elapsed + 0.8 + random() * 1.7
      }

      for (let index = active.length - 1; index >= 0; index -= 1) {
        if (elapsed - active[index].startedAt >= active[index].duration) {
          active.splice(index, 1)
        }
      }

      if (elapsed >= nextAt && active.length < options.maxConcurrent) {
        const pool = options.behaviors.filter(spec => spec.id !== lastBehaviorId)
        const spec = pool[Math.floor(random() * pool.length)]
        const duration = spec.minDuration + random() * (spec.maxDuration - spec.minDuration)
        const side = spec.mirrored ? (random() < 0.5 ? -1 : 1) : 1

        active.push({ spec, side, startedAt: elapsed, duration })
        lastBehaviorId = spec.id

        // The next behavior starts near the end of this one, after a calm gap —
        // a rotating gallery rhythm (Mate-Engine idles every ~12s), not a twitch.
        const gap = options.minGap + random() * (options.maxGap - options.minGap)

        nextAt = elapsed + duration * (0.75 + random() * 0.25) + gap
      }
    },

    active(): readonly ActiveBehavior[] {
      return active
    }
  }
}

export function createPetLiveness(options: PetLivenessOptions = {}): {
  frame(elapsed: number, state: PetState, armSigns: ArmSigns): PetLivenessFrame
  activeBehaviorIds(): string[]
} {
  const random = options.random ?? Math.random
  const handDirector = createHandPostureDirector(random)
  const ambient = createPool(
    {
      behaviors: AMBIENT_BEHAVIORS,
      minIntensity: AMBIENT_MIN_INTENSITY,
      maxConcurrent: AMBIENT_MAX_CONCURRENT,
      initialDelay: AMBIENT_INITIAL_DELAY_SECONDS,
      minGap: AMBIENT_MIN_GAP_SECONDS,
      maxGap: AMBIENT_MAX_GAP_SECONDS
    },
    random
  )
  const special = createPool(
    {
      behaviors: SPECIAL_BEHAVIORS,
      minIntensity: SPECIAL_MIN_INTENSITY,
      maxConcurrent: SPECIAL_MAX_CONCURRENT,
      initialDelay: SPECIAL_INITIAL_DELAY_SECONDS,
      minGap: SPECIAL_MIN_GAP_SECONDS,
      maxGap: SPECIAL_MAX_GAP_SECONDS
    },
    random
  )

  return {
    frame(elapsed: number, state: PetState, armSigns: ArmSigns): PetLivenessFrame {
      const intensity = STATE_LIVENESS_INTENSITY[state] ?? 1

      ambient.update(elapsed, intensity)
      special.update(elapsed, intensity)
      handDirector.update(elapsed, intensity)

      const pose: VrmPetPose = {}
      const gazeBias = { x: 0, y: 0 }
      const handPose = handDirector.pose()

      if (Object.keys(handPose).length > 0) {
        addVrmPose(pose, flipArmRotationZ(handPose, armSigns.left, armSigns.right))
      }

      for (const behavior of [...ambient.active(), ...special.active()]) {
        const progress = clamp01((elapsed - behavior.startedAt) / behavior.duration)
        const env = envelope(progress)
        const contribution = behavior.spec.contribute(progress, env, behavior.side)

        if (contribution.pose) {
          addVrmPose(pose, flipArmRotationZ(contribution.pose, armSigns.left, armSigns.right))
        }

        gazeBias.x += (contribution.gaze?.x ?? 0) * intensity
        gazeBias.y += (contribution.gaze?.y ?? 0) * intensity
      }

      return { pose, gazeBias }
    },

    activeBehaviorIds(): string[] {
      return [...ambient.active(), ...special.active()].map(behavior => behavior.spec.id).concat(handDirector.ids())
    }
  }
}