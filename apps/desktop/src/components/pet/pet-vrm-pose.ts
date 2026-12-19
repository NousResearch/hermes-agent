import type { PetState } from '@/store/pet'

// Bones the renderer animates. Extra bones (hands/shoulders/upper legs) are optional:
// `getNormalizedBoneNode` returns null for models that lack them and the render loop skips
// nulls, so adding them is safe and degrades gracefully. See mate-engine-anim-insights.md —
// MateEngine's idle moves hands in 15-17/18 clips, upper legs in 16-18, so these close the gap.
// rightLowerArm is needed for symmetric arm crossings (arms folded / hands clasped).
export const VRM_PET_BONES = [
  'head',
  'hips',
  'spine',
  'chest',
  'leftUpperArm',
  'leftLowerArm',
  'rightUpperArm',
  'rightLowerArm',
  'leftHand',
  'rightHand',
  'leftShoulder',
  'rightShoulder',
  'leftUpperLeg',
  'rightUpperLeg'
] as const

export type VrmPetBone = (typeof VRM_PET_BONES)[number]
export type VrmPetRotation = { x: number; y: number; z: number }
export type VrmPetPose = Partial<Record<VrmPetBone, VrmPetRotation>>

const POSES: Record<PetState, VrmPetPose> = {
  idle: {},
  run: { spine: { x: -0.12, y: 0, z: 0 }, head: { x: 0.08, y: 0, z: 0 }, rightUpperArm: { x: 0, y: 0, z: 0.3 } },
  review: { spine: { x: 0.05, y: 0, z: 0 }, head: { x: 0.12, y: 0, z: 0.04 }, leftUpperArm: { x: 0, y: 0, z: -0.7 }, leftLowerArm: { x: 0, y: 0, z: 0.65 } },
  waiting: { head: { x: -0.06, y: 0, z: 0 }, spine: { x: -0.04, y: 0, z: 0 } },
  wave: { rightUpperArm: { x: 0, y: 0, z: -1.05 } },
  jump: { hips: { x: -0.12, y: 0, z: 0 }, rightUpperArm: { x: 0, y: 0, z: -0.7 }, leftUpperArm: { x: 0, y: 0, z: 0.7 } },
  failed: { spine: { x: 0.22, y: 0, z: 0 }, head: { x: 0.42, y: 0, z: 0 } }
}

/** Arm directions are measured in the normalized humanoid's rest pose. */
export function vrmPoseTarget(state: PetState, leftArmX: number, rightArmX: number): VrmPetPose {
  const leftSign = Math.sign(leftArmX) || -1
  const rightSign = Math.sign(rightArmX) || 1
  const pose = POSES[state]
  const left = pose.leftUpperArm ?? { x: 0, y: 0, z: -1.2 }
  const right = pose.rightUpperArm ?? { x: 0, y: 0, z: 1.2 }

  return {
    ...pose,
    leftUpperArm: { ...left, z: left.z * leftSign },
    ...(pose.leftLowerArm ? { leftLowerArm: { ...pose.leftLowerArm, z: pose.leftLowerArm.z * leftSign } } : {}),
    rightUpperArm: { ...right, z: right.z * -rightSign }
  }
}

/** Distance from point p to the segment a-b (world space, plain number triples). */
export function distanceToSegment(p: number[], a: number[], b: number[]): number {
  const abx = b[0] - a[0]
  const aby = b[1] - a[1]
  const abz = b[2] - a[2]
  const apx = p[0] - a[0]
  const apy = p[1] - a[1]
  const apz = p[2] - a[2]
  const len2 = abx * abx + aby * aby + abz * abz

  const t = len2 === 0 ? 0 : Math.min(1, Math.max(0, (apx * abx + apy * aby + apz * abz) / len2))
  const cx = a[0] + t * abx
  const cy = a[1] + t * aby
  const cz = a[2] + t * abz
  const dx = p[0] - cx
  const dy = p[1] - cy
  const dz = p[2] - cz

  return Math.sqrt(dx * dx + dy * dy + dz * dz)
}

/** True when point p lies inside the vertical capsule spanning a-b with radius. */
export function insideBodyCapsule(p: number[], a: number[], b: number[], radius: number): boolean {
  return distanceToSegment(p, a, b) < radius
}
