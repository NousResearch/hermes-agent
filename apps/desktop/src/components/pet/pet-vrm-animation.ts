import type { PerspectiveCamera, Vector3 } from 'three'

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
  return { x: -gaze.y * 0.2, y: gaze.x * 0.36 }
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

  if (state === 'idle') {
    const weightShift = Math.sin(elapsed * 0.35)
    addRotation(pose, 'hips', { x: 0, y: 0, z: weightShift * 0.025 })
    addRotation(pose, 'spine', { x: 0, y: 0, z: -weightShift * 0.018 })
    addRotation(pose, 'chest', { x: Math.sin(elapsed * 1.4) * 0.012, y: 0, z: 0 })
    addRotation(pose, 'head', { x: Math.sin(elapsed * 0.75) * 0.008, y: 0, z: -weightShift * 0.01 })
  }

  return pose
}
