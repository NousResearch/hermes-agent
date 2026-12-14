import { Vector3 } from 'three'
import { describe, expect, it } from 'vitest'

import { vrmPoseTarget } from './pet-vrm-pose'

function posedHeight(armX: number, angle: number): number {
  return new Vector3(armX, 0, 0).applyAxisAngle(new Vector3(0, 0, 1), angle).y
}

describe('VRM pet poses', () => {
  it.each([[-1, 1], [1, -1]])('lowers both arms in idle for rest directions %i and %i', (leftX, rightX) => {
    const pose = vrmPoseTarget('idle', leftX, rightX)

    expect(posedHeight(leftX, pose.leftUpperArm!.z)).toBeLessThan(-0.9)
    expect(posedHeight(rightX, pose.rightUpperArm!.z)).toBeLessThan(-0.9)
  })

  it.each([[-1, 1], [1, -1]])('raises the waving arm and keeps the other relaxed', (leftX, rightX) => {
    const pose = vrmPoseTarget('wave', leftX, rightX)

    expect(posedHeight(leftX, pose.leftUpperArm!.z)).toBeLessThan(-0.9)
    expect(posedHeight(rightX, pose.rightUpperArm!.z)).toBeGreaterThan(0.8)
  })

  it('retains the relaxed arms for a state that only moves the head and spine', () => {
    const idle = vrmPoseTarget('idle', -1, 1)
    const waiting = vrmPoseTarget('waiting', -1, 1)

    expect(waiting.leftUpperArm).toEqual(idle.leftUpperArm)
    expect(waiting.rightUpperArm).toEqual(idle.rightUpperArm)
    expect(waiting.head).toBeDefined()
  })
})
