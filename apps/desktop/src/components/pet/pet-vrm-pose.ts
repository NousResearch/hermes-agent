import type { PetState } from '@/store/pet'

export const VRM_PET_BONES = ['head', 'hips', 'spine', 'chest', 'leftUpperArm', 'leftLowerArm', 'rightUpperArm'] as const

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
