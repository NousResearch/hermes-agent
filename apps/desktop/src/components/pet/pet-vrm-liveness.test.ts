import { Vector3 } from 'three'
import { describe, expect, it } from 'vitest'

import { flipArmRotationZ, headGazeRotation, idleOscillation, spineGazeRotation, STATE_LIVENESS_INTENSITY } from './pet-vrm-animation'
import { createPetLiveness, createSeededRandom } from './pet-vrm-liveness'

const ARM_SIGNS = { left: -1, right: 1 }
const SPECIAL_IDS = new Set(['swayTurn', 'handWave', 'shrug', 'pose', 'groove'])

function posedHeight(armX: number, angle: number): number {
  return new Vector3(armX, 0, 0).applyAxisAngle(new Vector3(0, 0, 1), angle).y
}

function sampleFrames(seed: number, frames: number, state: 'idle' | 'wave'): string[] {
  const liveness = createPetLiveness({ random: createSeededRandom(seed) })
  const out: string[] = []

  for (let frame = 0; frame < frames; frame += 1) {
    const { pose, gazeBias } = liveness.frame(frame / 30, state, ARM_SIGNS)

    out.push(JSON.stringify({ pose, gazeBias, ids: liveness.activeBehaviorIds() }))
  }

  return out
}

describe('pet liveness', () => {
  it('produces identical motion for the same seed and divergent motion across seeds', () => {
    expect(sampleFrames(42, 900, 'idle')).toEqual(sampleFrames(42, 900, 'idle'))
    expect(sampleFrames(42, 900, 'idle')).not.toEqual(sampleFrames(7, 900, 'idle'))
  })

  it('rotates a varied idle gallery while idle', () => {
    const liveness = createPetLiveness({ random: createSeededRandom(1234) })
    const seen = new Set<string>()

    for (let frame = 0; frame < 30 * 240; frame += 1) {
      liveness.frame(frame / 30, 'idle', ARM_SIGNS)

      for (const id of liveness.activeBehaviorIds()) {
        seen.add(id)
      }
    }

    expect(seen.size).toBeGreaterThanOrEqual(6)
  })

  it('keeps every pose delta and gaze bias finite and bounded', () => {
    const liveness = createPetLiveness({ random: createSeededRandom(99) })
    let maxComponent = 0
    let maxGazeBias = 0

    for (let frame = 0; frame < 30 * 300; frame += 1) {
      const { pose, gazeBias } = liveness.frame(frame / 30, 'idle', ARM_SIGNS)

      for (const rotation of Object.values(pose)) {
        if (!rotation) {
          continue
        }

        for (const component of [rotation.x, rotation.y, rotation.z]) {
          expect(Number.isFinite(component)).toBe(true)
          maxComponent = Math.max(maxComponent, Math.abs(component))
        }
      }

      maxGazeBias = Math.max(maxGazeBias, Math.abs(gazeBias.x), Math.abs(gazeBias.y))
    }

    expect(maxComponent).toBeLessThanOrEqual(2)
    expect(maxGazeBias).toBeLessThanOrEqual(2)
  })

  it('suppresses idle behaviors during gesture states and resumes without a backlog', () => {
    const liveness = createPetLiveness({ random: createSeededRandom(7) })

    for (let frame = 0; frame < 30 * 20; frame += 1) {
      liveness.frame(frame / 30, 'wave', ARM_SIGNS)
      expect(liveness.activeBehaviorIds()).toEqual([])
    }

    let resumes = 0
    let hadBehavior = false

    for (let frame = 30 * 20; frame < 30 * 24; frame += 1) {
      liveness.frame(frame / 30, 'idle', ARM_SIGNS)
      const hasBehavior = liveness.activeBehaviorIds().length > 0

      if (hasBehavior && !hadBehavior) {
        resumes += 1
      }

      hadBehavior = hasBehavior
    }

    expect(resumes).toBeGreaterThanOrEqual(1)
  })

  it('keeps continuous oscillation bounded at any elapsed time', () => {
    // Oscillation = the time-VARYING part of idleOscillation. Constant rest
    // offsets (the elbow-flexion base that kills the mannequin stretch) are not
    // oscillation; they get their own test. Guard the varying part by range.
    const mins = new Map<string, number>()
    const maxs = new Map<string, number>()

    for (const elapsed of [0, 0.1, 1, 2.3, 10, 100, 1e5, 1e7]) {
      const pose = idleOscillation(elapsed, 1)

      for (const [name, rotation] of Object.entries(pose)) {
        if (!rotation) {
          continue
        }

        for (const axis of ['x', 'y', 'z'] as const) {
          const key = `${name}.${axis}`
          const value = rotation[axis]
          mins.set(key, Math.min(mins.get(key) ?? value, value))
          maxs.set(key, Math.max(maxs.get(key) ?? value, value))
        }
      }
    }

    for (const [key, min] of mins) {
      // Largest idle oscillation amplitude is ±0.065 (spine.z / hips.y sway),
      // i.e. true range 0.13; sampled range can only be smaller. 0.15 leaves
      // headroom while still catching amplitude blowups and drift.
      expect(maxs.get(key)! - min).toBeLessThanOrEqual(0.15)
    }
  })

  it('scales oscillation down for gesture states and fully for idle', () => {
    expect(STATE_LIVENESS_INTENSITY.idle).toBe(1)
    expect(STATE_LIVENESS_INTENSITY.failed).toBeLessThan(STATE_LIVENESS_INTENSITY.idle)
    expect(STATE_LIVENESS_INTENSITY.wave).toBeLessThan(STATE_LIVENESS_INTENSITY.idle)

    const idle = idleOscillation(3.1, STATE_LIVENESS_INTENSITY.idle)
    const failed = idleOscillation(3.1, STATE_LIVENESS_INTENSITY.failed)

    expect(Math.abs(idle.hips!.y)).toBeGreaterThanOrEqual(Math.abs(failed.hips!.y))
    expect(Math.abs(idle.hips!.y)).toBeGreaterThan(0)
  })

  it('keeps the hips yaw-only so the feet stay on the ground plane', () => {
    // The legs hang from the hips bone: any hips x/z rotation swings the feet
    // in an arc and lifts them off the ground (the pet has no IK). Lean must
    // live on the spine/chest instead. This is the regression guard for the
    // "moves like a balloon" bug.
    for (const state of ['idle', 'waiting', 'review', 'run'] as const) {
      const liveness = createPetLiveness({ random: createSeededRandom(4242) })
      let maxHipsX = 0
      let maxHipsZ = 0
      let sawHipsYaw = false

      for (let frame = 0; frame < 30 * 300; frame += 1) {
        const { pose } = liveness.frame(frame / 30, state, ARM_SIGNS)

        maxHipsX = Math.max(maxHipsX, Math.abs(pose.hips?.x ?? 0))
        maxHipsZ = Math.max(maxHipsZ, Math.abs(pose.hips?.z ?? 0))

        if (Math.abs(pose.hips?.y ?? 0) > 0) {
          sawHipsYaw = true
        }
      }

      expect(maxHipsX).toBe(0)
      expect(maxHipsZ).toBe(0)

      if (state === 'idle') {
        expect(sawHipsYaw).toBe(true)
      }
    }
  })

  it('raises stretched arms identically for either rig arm orientation', () => {
    const delta = {
      leftUpperArm: { x: 0, y: 0, z: 0.3 },
      rightUpperArm: { x: 0, y: 0, z: -0.3 }
    }

    for (const [leftX, rightX] of [[-1, 1], [1, -1]] as const) {
      const flipped = flipArmRotationZ(delta, Math.sign(leftX) || -1, Math.sign(rightX) || 1)

      expect(posedHeight(leftX, flipped.leftUpperArm!.z)).toBeGreaterThan(0)
      expect(posedHeight(rightX, flipped.rightUpperArm!.z)).toBeGreaterThan(0)
    }
  })

  it('tracks the cursor with a stronger head turn than spine follow', () => {
    const head = headGazeRotation({ x: 1, y: 0 })
    const spine = spineGazeRotation({ x: 1, y: 0 })

    expect(head.y).toBeGreaterThan(spine.y)
    expect(spine.y).toBeGreaterThan(0)
  })

  it('mixes specials into every calm state and never into gesture states', () => {
    const seenSpecials = new Set<string>()
    const idle = createPetLiveness({ random: createSeededRandom(2024) })

    for (let frame = 0; frame < 30 * 300; frame += 1) {
      idle.frame(frame / 30, 'idle', ARM_SIGNS)

      for (const id of idle.activeBehaviorIds()) {
        if (SPECIAL_IDS.has(id)) {
          seenSpecials.add(id)
        }
      }
    }

    // Bold punctuation should appear repeatedly while idle...
    expect(seenSpecials.size).toBeGreaterThanOrEqual(3)

    // ...and mix into every calm state (specials are natural behavior, not a
    // state semaphore): run is the lowest calm intensity at 0.45.
    for (const state of ['waiting', 'review', 'run'] as const) {
      const liveness = createPetLiveness({ random: createSeededRandom(555) })
      const seen = new Set<string>()

      for (let frame = 0; frame < 30 * 180; frame += 1) {
        liveness.frame(frame / 30, state, ARM_SIGNS)

        for (const id of liveness.activeBehaviorIds()) {
          if (SPECIAL_IDS.has(id)) {
            seen.add(id)
          }
        }
      }

      expect(seen.size).toBeGreaterThanOrEqual(2)
    }

    // Gesture states stay clean so the gesture reads.
    for (const state of ['wave', 'jump', 'failed'] as const) {
      const liveness = createPetLiveness({ random: createSeededRandom(555) })

      for (let frame = 0; frame < 30 * 60; frame += 1) {
        liveness.frame(frame / 30, state, ARM_SIGNS)
        expect(liveness.activeBehaviorIds().filter(id => SPECIAL_IDS.has(id))).toEqual([])
      }
    }
  })

  it('produces a bold root sway during idle that exceeds the ambient cap', () => {
    const liveness = createPetLiveness({ random: createSeededRandom(31337) })
    let maxHipsY = 0

    for (let frame = 0; frame < 30 * 300; frame += 1) {
      const { pose } = liveness.frame(frame / 30, 'idle', ARM_SIGNS)
      maxHipsY = Math.max(maxHipsY, Math.abs(pose.hips?.y ?? 0))
    }

    // Ambient oscillation alone is capped at 0.08; anything bolder must come
    // from the special pool (swayTurn/groove root sway).
    expect(maxHipsY).toBeGreaterThan(0.2)
    expect(maxHipsY).toBeLessThanOrEqual(1.2)
  })

  it('mirrors hand z deltas with the same convention as arms', () => {
    const delta = {
      leftHand: { x: 0, y: 0, z: 0.4 },
      rightHand: { x: 0, y: 0, z: -0.4 }
    }

    for (const [leftX, rightX] of [[-1, 1], [1, -1]] as const) {
      const flipped = flipArmRotationZ(delta, Math.sign(leftX) || -1, Math.sign(rightX) || 1)

      expect(flipped.leftHand!.z).toBeCloseTo(0.4 * (Math.sign(leftX) || -1))
      expect(flipped.rightHand!.z).toBeCloseTo(-0.4 * -(Math.sign(rightX) || 1))
    }
  })

  it('rotates hand postures through the posture director', () => {
    // User observation: humans never hold a symmetric mannequin stretch —
    // hands are always doing something. Postures are the continuous director,
    // not gallery punctuation.
    const POSTURES = new Set(['armsFolded', 'handsBehindBack', 'handsClasped', 'handsTogether'])
    const liveness = createPetLiveness({ random: createSeededRandom(2468) })
    const seen = new Set<string>()

    for (let frame = 0; frame < 30 * 600; frame += 1) {
      liveness.frame(frame / 30, 'idle', ARM_SIGNS)

      for (const id of liveness.activeBehaviorIds()) {
        if (POSTURES.has(id)) {
          seen.add(id)
        }
      }
    }

    expect(seen.size).toBe(4)
  })

  it('keeps hand postures dominant over the symmetric rest', () => {
    // The rest (arms aside) must be the rare exception, not the dominant pose.
    const POSTURES = new Set(['armsFolded', 'handsBehindBack', 'handsClasped', 'handsTogether'])
    const liveness = createPetLiveness({ random: createSeededRandom(1357) })
    let engaged = 0
    let samples = 0

    for (let frame = 0; frame < 30 * 600; frame += 1) {
      liveness.frame(frame / 30, 'idle', ARM_SIGNS)
      samples += 1

      if (liveness.activeBehaviorIds().some(id => POSTURES.has(id))) {
        engaged += 1
      }
    }

    expect(engaged / samples).toBeGreaterThanOrEqual(0.6)
  })

  it('is deterministic under a seeded rng', () => {
    const ids = (seed: number): string[] => {
      const liveness = createPetLiveness({ random: createSeededRandom(seed) })
      const out: string[] = []

      for (let frame = 0; frame < 30 * 120; frame += 1) {
        liveness.frame(frame / 30, 'idle', ARM_SIGNS)
        out.push(liveness.activeBehaviorIds().join('+'))
      }

      return out
    }

    expect(ids(42)).toEqual(ids(42))
    expect(ids(42)).not.toEqual(ids(43))
  })

  it('stays suppressed during gesture states', () => {
    // Wave/jump/failed carry their own arm poses; the director must not stack
    // elbow flexion on top of a gesture.
    const liveness = createPetLiveness({ random: createSeededRandom(7) })

    for (let frame = 0; frame < 300; frame += 1) {
      const f = liveness.frame(10 + frame / 30, 'wave', ARM_SIGNS)

      expect(f.pose.leftLowerArm).toBeUndefined()
    }
  })

  it('rests with active hands: no symmetric mannequin stretch', () => {
    const pose = idleOscillation(0, 1)

    // The REST pose itself carries elbow flexion (forward = left y negative /
    // right positive; model faces -Z in the app world), left elbow more bent
    // than right. If this ever regresses to straight symmetric arms, the
    // mannequin stretch returns as the dominant pose.
    expect(pose.leftLowerArm!.y).toBeLessThan(-0.3)
    expect(pose.rightLowerArm!.y).toBeGreaterThan(0.3)
    expect(Math.abs(pose.leftLowerArm!.y)).toBeGreaterThan(Math.abs(pose.rightLowerArm!.y))
    expect(pose.leftUpperArm!.z).toBeGreaterThan(pose.rightUpperArm!.z)
  })

  it('drives hand postures on visible bend axes, not invisible twist', () => {
    // Regression guard: arm bones' local X is the long axis (twist = invisible
    // on symmetric limbs). Elbow flexion must ride rotation.y with real
    // magnitude, or the hand postures render as nothing at all.
    const liveness = createPetLiveness({ random: createSeededRandom(2468) })
    let maxElbowFlex = 0

    for (let frame = 0; frame < 30 * 600; frame += 1) {
      const f = liveness.frame(frame / 30, 'idle', ARM_SIGNS)

      if (liveness.activeBehaviorIds().includes('armsFolded')) {
        maxElbowFlex = Math.max(maxElbowFlex, Math.abs(f.pose.leftLowerArm?.y ?? 0))
      }
    }

    expect(maxElbowFlex).toBeGreaterThan(1)
  })

  it('moves hands and legs additively without breaking the pose bound', () => {
    const liveness = createPetLiveness({ random: createSeededRandom(808) })
    let sawHand = false
    let sawLeg = false

    for (let frame = 0; frame < 30 * 600; frame += 1) {
      const { pose } = liveness.frame(frame / 30, 'idle', ARM_SIGNS)

      if (pose.leftHand || pose.rightHand) {
        sawHand = true
      }

      if (pose.leftUpperLeg || pose.rightUpperLeg) {
        sawLeg = true
      }

      for (const rotation of Object.values(pose)) {
        if (!rotation) {
          continue
        }

        // Cap 2.0 rad: elbow flexion for crossed-arm postures legitimately
        // exceeds the old 1.2 sanity bound; 2.0 still catches runaway values.
        expect(Math.abs(rotation.x)).toBeLessThanOrEqual(2)
        expect(Math.abs(rotation.y)).toBeLessThanOrEqual(2)
        expect(Math.abs(rotation.z)).toBeLessThanOrEqual(2)
      }
    }

    expect(sawHand).toBe(true)
    expect(sawLeg).toBe(true)
  })
})