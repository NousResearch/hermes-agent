import type { Object3D, PerspectiveCamera, Vector3 } from 'three'

import type { PetState } from '@/store/pet'

import { type VrmPetPose, type VrmPetRotation, vrmPoseTarget } from './pet-vrm-pose'

export const BLINK_DURATION_SECONDS = 0.14

const MIN_BLINK_INTERVAL_SECONDS = 2
const MAX_BLINK_INTERVAL_SECONDS = 6
const MAX_SIMULATION_DELTA_SECONDS = 0.05

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value))
}

function smoothstep(value: number): number {
  const amount = clamp(value, 0, 1)

  return amount * amount * (3 - 2 * amount)
}

function addRotation(pose: VrmPetPose, bone: keyof VrmPetPose, rotation: VrmPetRotation): void {
  const current = pose[bone] ?? { x: 0, y: 0, z: 0 }
  pose[bone] = { x: current.x + rotation.x, y: current.y + rotation.y, z: current.z + rotation.z }
}

export function boundedSimulationDelta(deltaSeconds: number): number {
  return clamp(deltaSeconds, 0, MAX_SIMULATION_DELTA_SECONDS)
}

export function dampingFactor(deltaSeconds: number, response: number): number {
  return 1 - Math.exp(-Math.max(0, response) * boundedSimulationDelta(deltaSeconds))
}

export function setPetRoamYaw(scene: Object3D, baseYaw: number, roamYaw: number): void {
  scene.rotation.y = baseYaw + roamYaw
}

export function createPetDragMotion() {
  let previous: { x: number; y: number; time: number } | null = null
  let velocity = { x: 0, y: 0 }
  let lean = { x: 0, y: 0 }

  return {
    begin(x: number, y: number, time: number) {
      previous = { x, y, time }
      velocity = { x: 0, y: 0 }
    },
    move(x: number, y: number, time: number) {
      if (previous && time > previous.time) {
        const seconds = (time - previous.time) / 1000
        velocity = { x: clamp((x - previous.x) / seconds, -1200, 1200), y: clamp((y - previous.y) / seconds, -1200, 1200) }
        previous = { x, y, time }
      }
    },
    end() {
      previous = null
      velocity = { x: 0, y: 0 }
    },
    reset() {
      previous = null
      velocity = { x: 0, y: 0 }
      lean = { x: 0, y: 0 }
    },
    update(now: number, delta: number) {
      const active = previous !== null && now - previous.time < 100
      const factor = dampingFactor(delta, active ? 9 : 5)
      lean.x += ((active ? velocity.x / 1200 : 0) - lean.x) * factor
      lean.y += ((active ? velocity.y / 1200 : 0) - lean.y) * factor
      return lean
    }
  }
}

export type PetDragMotion = ReturnType<typeof createPetDragMotion>

export function completionGestureWeight(state: PetState, stateElapsed: number): number {
  return state === 'wave' || state === 'jump' ? 1 - smoothstep(stateElapsed / 1.8) : 0
}

export function nextBlinkDelay(random: () => number): number {
  return MIN_BLINK_INTERVAL_SECONDS + clamp(random(), 0, 1) * (MAX_BLINK_INTERVAL_SECONDS - MIN_BLINK_INTERVAL_SECONDS)
}

export function blinkWeight(elapsed: number, startedAt: number, duration = BLINK_DURATION_SECONDS): number {
  const progress = (elapsed - startedAt) / duration

  return progress < 0 || progress > 1 ? 0 : Math.sin(Math.PI * progress)
}

export interface PetGaze {
  x: number
  y: number
}

export function headGazeRotation(gaze: PetGaze): { x: number; y: number } {
  return { x: -gaze.y * 0.32, y: gaze.x * 0.55 }
}

/** The spine trails the head's cursor tracking at a lower gain, like Mate-Engine's spine follow. */
export function spineGazeRotation(gaze: PetGaze): { x: number; y: number } {
  return { x: 0, y: gaze.x * 0.2 }
}

/** Per-state "how alive is she right now" scale: 1 for idle, near-zero for brief gesture states. */
export const STATE_LIVENESS_INTENSITY: Record<PetState, number> = {
  idle: 1,
  waiting: 0.85,
  review: 0.65,
  run: 0.45,
  wave: 0.15,
  jump: 0.15,
  failed: 0.1
}

/**
 * Continuous idle oscillation layered under every state pose: breathing, a slow
 * weight shift, root yaw sway, head bob, arm sway and a very slow posture drift.
 * Frequencies are deliberately incommensurate so the combined pattern never
 * visibly loops. Arm z deltas use the pre-flip POSES convention; callers flip
 * them with the rig's actual arm directions via flipArmRotationZ.
 *
 * The root sway (hips.y) is Mate-Engine's signature idle move — her 18 idle
 * clips all oscillate the root quaternion (path length 44-282 deg back and
 * forth, net rotation zero). The ambient amplitude stays deliberately small
 * (test-capped at 0.08 rad); the bold turns live in the liveness special pool.
 *
 * GROUNDING RULE: the hips bone only ever rotates on Y (yaw). The legs hang
 * from the hips, so any hips x/z rotation swings the feet in an arc and lifts
 * them off the ground plane (the pet has no IK to plant them — Mate-Engine
 * gets that from Unity's muscle system). Roll/pitch lean therefore lives on
 * the spine/chest: pelvis level, torso leans, feet stay put.
 */
export function idleOscillation(elapsed: number, intensity: number): VrmPetPose {
  const scale = Math.max(0, intensity)
  const breath = Math.sin(elapsed * 1.5)
  const weightShift = Math.sin(elapsed * 0.35)
  const rootSway = Math.sin(elapsed * 0.22 + 0.5)
  const headBob = Math.sin(elapsed * 0.7 + 1.3)
  const armSway = Math.sin(elapsed * 0.55 + 0.7)
  const postureDrift = Math.sin(elapsed * 0.19 + 2.1)

  return {
    chest: { x: 0.028 * breath * scale, y: 0, z: 0 },
    spine: { x: 0.014 * breath * scale, y: 0.02 * postureDrift * scale, z: -0.065 * weightShift * scale },
    hips: { x: 0, y: 0.06 * rootSway * scale, z: 0 },
    head: { x: 0.018 * headBob * scale, y: 0.025 * postureDrift * scale, z: -0.035 * weightShift * scale },
    // Constant hand activity: humans never rest in a symmetric mannequin
    // stretch, and the user confirmed the arms-aside equilibrium reads wrong.
    // The REST pose itself now carries elbow flexion + slight shoulder flexion
    // (hands loosely engaged in front), so the symmetric stretch is the
    // exception, not the dominant pose. SIGN MAP: forward elbow flexion =
    // leftLowerArm y NEGATIVE / right POSITIVE (model faces -Z in app world);
    // left elbow rests more bent than right for natural asymmetry.
    // Continuous arm underlay: the user wants NO static main pose — "more or
    // less constant movements with pauses in the end position". The pauses come
    // from the behavior envelopes' hold plateaus; the constant movement comes
    // from these always-on oscillators (elbow flexion breathe, wrist breathe)
    // plus a slight abduction so hands never hang touching the hips/thighs.
    // REST CONSTANTS are intensity-independent (they are her resting posture,
    // present in every state; cross-state pose comparisons cancel them); only
    // the oscillating terms scale with state intensity. Oscillation amplitudes
    // 0.07 keep each component's range <= 0.14 (test cap 0.15).
    leftUpperArm: { x: 0, y: -0.12, z: 0.06 + 0.04 * armSway * scale },
    rightUpperArm: { x: 0, y: 0.12, z: -0.06 - 0.04 * armSway * scale },
    leftLowerArm: { x: 0, y: -0.6 - 0.07 * Math.sin(elapsed * 0.8 + 1.3) * scale, z: 0 },
    rightLowerArm: { x: 0, y: 0.45 + 0.07 * Math.sin(elapsed * 0.8 + 1.3) * scale, z: 0 },
    leftHand: { x: 0, y: 0, z: 0.07 * Math.sin(elapsed * 1.1 + 0.7) * scale },
    rightHand: { x: 0, y: 0, z: -0.07 * Math.sin(elapsed * 1.1 + 0.7) * scale }
  }
}

/** Additively merges `extra` bone rotations into `base`, creating entries as needed. */
export function addVrmPose(base: VrmPetPose, extra: VrmPetPose): void {
  for (const name of Object.keys(extra) as (keyof VrmPetPose)[]) {
    const delta = extra[name]

    if (!delta) {
      continue
    }

    const current = base[name] ?? { x: 0, y: 0, z: 0 }

    base[name] = { x: current.x + delta.x, y: current.y + delta.y, z: current.z + delta.z }
  }
}

/** Mirrors pre-flip arm/hand z deltas into the rig's actual arm directions (same convention as vrmPoseTarget). */
export function flipArmRotationZ(pose: VrmPetPose, leftSign: number, rightSign: number): VrmPetPose {
  const flipped: VrmPetPose = { ...pose }

  if (flipped.leftUpperArm) {
    flipped.leftUpperArm = { ...flipped.leftUpperArm, z: flipped.leftUpperArm.z * leftSign }
  }

  if (flipped.leftLowerArm) {
    flipped.leftLowerArm = { ...flipped.leftLowerArm, z: flipped.leftLowerArm.z * leftSign }
  }

  if (flipped.leftHand) {
    flipped.leftHand = { ...flipped.leftHand, z: flipped.leftHand.z * leftSign }
  }

  if (flipped.rightUpperArm) {
    flipped.rightUpperArm = { ...flipped.rightUpperArm, z: flipped.rightUpperArm.z * -rightSign }
  }

  if (flipped.rightHand) {
    flipped.rightHand = { ...flipped.rightHand, z: flipped.rightHand.z * -rightSign }
  }

  return flipped
}

export function setCameraGazeTarget(target: Vector3, camera: PerspectiveCamera, distance: number, gaze: PetGaze): void {
  target.set(gaze.x * distance * 0.3, -gaze.y * distance * 0.3, 0).applyQuaternion(camera.quaternion).add(camera.position)
}

export function gazeFromPointer(
  rect: Pick<DOMRectReadOnly, 'left' | 'top' | 'width' | 'height'>,
  viewport: { width: number; height: number },
  clientX: number,
  clientY: number
): PetGaze {
  if (rect.width <= 0 || rect.height <= 0 || viewport.width <= 0 || viewport.height <= 0 || clientX < 0 || clientX > viewport.width || clientY < 0 || clientY > viewport.height) {
    return { x: 0, y: 0 }
  }

  return {
    x: clamp((clientX - rect.left - rect.width / 2) / (viewport.width / 2), -1, 1),
    y: clamp((clientY - rect.top - rect.height / 2) / (viewport.height / 2), -1, 1)
  }
}

export function vrmPetPoseAt(
  state: PetState,
  leftArmX: number,
  rightArmX: number,
  stateElapsed: number,
  elapsed: number
): VrmPetPose {
  const pose = vrmPoseTarget(state, leftArmX, rightArmX)

  if (state === 'review') {
    const direction = Math.sign(leftArmX) || -1
    addRotation(pose, 'leftLowerArm', { x: 0, y: 0, z: Math.sin(stateElapsed * 1.6) * 0.12 * direction })
  }

  if (state === 'run') {
    const direction = Math.sign(rightArmX) || 1
    addRotation(pose, 'rightUpperArm', { x: 0, y: 0, z: Math.sin(stateElapsed * 2) * 0.2 * direction })
  }

  if (state === 'wave' || state === 'jump') {
    const idle = vrmPoseTarget('idle', leftArmX, rightArmX)
    const gesture = completionGestureWeight(state, stateElapsed)

    for (const name of ['leftUpperArm', 'rightUpperArm'] as const) {
      const target = pose[name]
      const resting = idle[name]

      if (!target || !resting) {
        continue
      }

      const waveOffset = state === 'wave' && name === 'rightUpperArm' ? Math.sin(stateElapsed * 13) * 0.16 * gesture : 0
      pose[name] = { ...target, z: resting.z + (target.z - resting.z) * gesture + waveOffset }
    }

    if (state === 'jump') {
      const hipTarget = pose.hips
      if (hipTarget) {
        pose.hips = { ...hipTarget, x: hipTarget.x * gesture }
      }
    }
  }

  // Continuous liveness oscillation under every state, scaled per state:
  // full aliveness while idle, a faint pulse during brief gesture states.
  const leftSign = Math.sign(leftArmX) || -1
  const rightSign = Math.sign(rightArmX) || 1
  addVrmPose(pose, flipArmRotationZ(idleOscillation(elapsed, STATE_LIVENESS_INTENSITY[state] ?? 1), leftSign, rightSign))

  return pose
}
