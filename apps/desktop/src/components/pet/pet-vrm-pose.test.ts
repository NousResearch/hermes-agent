import { Object3D, PerspectiveCamera, Vector3 } from 'three'
import { describe, expect, it } from 'vitest'

import { BLINK_DURATION_SECONDS, blinkWeight, boundedSimulationDelta, completionGestureWeight, createPetDragMotion, dampingFactor, gazeFromPointer, headGazeRotation, nextBlinkDelay, setCameraGazeTarget, setPetRoamYaw, vrmPetPoseAt } from './pet-vrm-animation'
import { distanceToSegment, insideBodyCapsule, vrmPoseTarget } from './pet-vrm-pose'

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

    expect(Math.abs(waiting.leftUpperArm!.z - idle.leftUpperArm!.z)).toBeLessThan(0.1)
    expect(Math.abs(waiting.rightUpperArm!.z - idle.rightUpperArm!.z)).toBeLessThan(0.1)
    expect(waiting.head).toBeDefined()
  })

  it.each([[-1, 1], [1, -1]])('bends and gently moves the thinking arm for either rig orientation', (leftX, rightX) => {
    const first = vrmPetPoseAt('review', leftX, rightX, 0, 0)
    const later = vrmPetPoseAt('review', leftX, rightX, 1, 1)
    // Relaxed-arm reference is idle's COMPOSED pose (it carries the same rest
    // underlay as every state); comparing against the raw table would measure
    // the underlay, not the review state's arm discipline.
    const idle = vrmPetPoseAt('idle', leftX, rightX, 0, 0)

    expect(posedHeight(leftX, first.leftUpperArm!.z)).toBeGreaterThan(posedHeight(leftX, idle.leftUpperArm!.z))
    expect(posedHeight(leftX, first.leftUpperArm!.z)).toBeLessThan(-0.5)
    expect(Math.abs(first.leftLowerArm!.z - later.leftLowerArm!.z)).toBeGreaterThan(0.1)
    expect(Math.abs(first.rightUpperArm!.z - idle.rightUpperArm!.z)).toBeLessThan(0.1)
  })

  it('animates the working arm before a reasoning event arrives', () => {
    const first = vrmPetPoseAt('run', -1, 1, 0, 0)
    const later = vrmPetPoseAt('run', -1, 1, 0.8, 0.8)
    const idle = vrmPoseTarget('idle', -1, 1)

    expect(posedHeight(1, first.rightUpperArm!.z)).toBeGreaterThan(posedHeight(1, idle.rightUpperArm!.z) + 0.5)
    expect(Math.abs(first.rightUpperArm!.z - later.rightUpperArm!.z)).toBeGreaterThan(0.15)
  })

  it('caps simulation delta after a stall or resume', () => {
    expect(boundedSimulationDelta(0.5)).toBe(0.05)
    expect(boundedSimulationDelta(-1)).toBe(0)
  })

  it('damps similarly at 30 and 60 frames per second', () => {
    const approach = (frames: number, delta: number) => {
      let value = 0
      const factor = dampingFactor(delta, 8)

      for (let frame = 0; frame < frames; frame += 1) {
        value += (1 - value) * factor
      }

      return value
    }

    expect(approach(30, 1 / 30)).toBeCloseTo(approach(60, 1 / 60), 3)
  })

  it('schedules blinks in the two-to-six second range and eases them closed then open', () => {
    expect(nextBlinkDelay(() => 0)).toBe(2)
    expect(nextBlinkDelay(() => 1)).toBe(6)
    expect(blinkWeight(0.1, 0.1)).toBe(0)
    expect(blinkWeight(0.1 + BLINK_DURATION_SECONDS / 2, 0.1)).toBeCloseTo(1)
    expect(blinkWeight(0.1 + BLINK_DURATION_SECONDS, 0.1)).toBeCloseTo(0)
  })

  it('tracks the pointer on either side of the pet throughout the window', () => {
    const rect = { left: 450, top: 300, width: 100, height: 200 }
    const viewport = { width: 1000, height: 800 }

    expect(gazeFromPointer(rect, viewport, 500, 400)).toEqual({ x: 0, y: 0 })
    expect(gazeFromPointer(rect, viewport, 100, 100).x).toBeLessThan(-0.5)
    expect(gazeFromPointer(rect, viewport, 900, 700).x).toBeGreaterThan(0.5)
    expect(gazeFromPointer(rect, viewport, 900, 700).y).toBeGreaterThan(0.5)
    expect(gazeFromPointer(rect, viewport, -1, 400)).toEqual({ x: 0, y: 0 })
  })

  it('turns the normalized head toward the pointer without reversing vertical gaze', () => {
    const front = new Vector3(0, 0, 1)
    const axis = new Vector3(0, 1, 0)
    const visibleDirection = (x: number) => front.clone().applyAxisAngle(axis, headGazeRotation({ x, y: 0 }).y).x

    expect(visibleDirection(-1)).toBeLessThan(-0.3)
    expect(visibleDirection(1)).toBeGreaterThan(0.3)
    expect(headGazeRotation({ x: 0, y: 1 }).x).toBe(-0.32)
  })

  it('reacts to drag velocity within bounds and settles after release or inactivity', () => {
    const motion = createPetDragMotion()
    motion.begin(0, 0, 0)
    motion.move(200, 100, 100)
    const moving = { ...motion.update(100, 1 / 30) }

    expect(moving.x).toBeGreaterThan(0)
    expect(moving.x).toBeLessThanOrEqual(1)
    expect(moving.y).toBeGreaterThan(0)
    motion.end()
    for (let frame = 0; frame < 60; frame += 1) {
      motion.update(100 + frame * 33, 1 / 30)
    }
    expect(Math.abs(motion.update(2200, 1 / 30).x)).toBeLessThan(0.001)
    motion.begin(0, 0, 3000)
    motion.move(100, 0, 3100)
    expect(motion.update(3100, 1 / 30).x).toBeGreaterThan(0)
    expect(motion.update(3300, 1 / 30).x).toBeLessThan(moving.x)
    motion.reset()
    expect(motion.update(3333, 1 / 30)).toEqual({ x: 0, y: 0 })
  })

  it.each([
    { version: '0.x', baseYaw: Math.PI, modelForward: -1 },
    { version: '1.0', baseYaw: 0, modelForward: 1 }
  ])('keeps VRM $version facing forward at rest and into the direction of travel', ({ baseYaw, modelForward }) => {
    const scene = new Object3D()
    const forward = () => new Vector3(0, 0, modelForward).applyEuler(scene.rotation)

    setPetRoamYaw(scene, baseYaw, 0)
    expect(forward().z).toBeCloseTo(1)
    setPetRoamYaw(scene, baseYaw, Math.PI / 2)
    expect(forward().x).toBeCloseTo(1)
    setPetRoamYaw(scene, baseYaw, -Math.PI / 2)
    expect(forward().x).toBeCloseTo(-1)
    setPetRoamYaw(scene, baseYaw, 0)
    expect(forward().z).toBeCloseTo(1)
  })

  it('places eye gaze targets in front of the avatar on the camera plane', () => {
    const camera = new PerspectiveCamera(28, 1, 0.1, 50)
    camera.position.set(0, 0, 4)
    camera.lookAt(0, 0, 0)
    const target = new Vector3()

    setCameraGazeTarget(target, camera, 4, { x: 1, y: -1 })

    expect(target.z).toBeCloseTo(4)
    expect(target.x).toBeCloseTo(1.2)
    expect(target.y).toBeCloseTo(1.2)
  })

  it('settles completion gestures and expressions after 1.8 seconds', () => {
    const wave = vrmPetPoseAt('wave', -1, 1, 2.5, 2.5)
    const jump = vrmPetPoseAt('jump', -1, 1, 2.5, 2.5)
    const idle = vrmPetPoseAt('idle', -1, 1, 0, 2.5)

    expect(Math.abs(wave.leftUpperArm!.z - idle.leftUpperArm!.z)).toBeLessThan(0.1)
    expect(Math.abs(wave.rightUpperArm!.z - idle.rightUpperArm!.z)).toBeLessThan(0.1)
    expect(Math.abs(jump.leftUpperArm!.z - idle.leftUpperArm!.z)).toBeLessThan(0.1)
    expect(Math.abs(jump.rightUpperArm!.z - idle.rightUpperArm!.z)).toBeLessThan(0.1)
    expect(completionGestureWeight('wave', 2.5)).toBe(0)
  })

  it('keeps idle micro-movement subtle and bounded', () => {
    const samples = Array.from({ length: 200 }, (_, index) => vrmPetPoseAt('idle', -1, 1, 0, index / 10))

    expect(Math.max(...samples.map(pose => Math.abs(pose.chest?.x ?? 0)))).toBeLessThan(0.035)
    expect(Math.max(...samples.map(pose => Math.abs(pose.hips?.z ?? 0)))).toBeLessThan(0.08)
  })
})

describe('collision math', () => {
  const hips = [0, 0, 0] as const
  const chest = [0, 1, 0] as const

  it('measures point-to-segment distance with endpoint clamping', () => {
    expect(distanceToSegment([0, 0.5, 0], [...hips], [...chest])).toBeCloseTo(0, 6)
    expect(distanceToSegment([0.3, 0.5, 0], [...hips], [...chest])).toBeCloseTo(0.3, 6)
    // Beyond the segment ends, distance is to the nearest endpoint.
    expect(distanceToSegment([0, -0.2, 0], [...hips], [...chest])).toBeCloseTo(0.2, 6)
    expect(distanceToSegment([0, 1.4, 0], [...hips], [...chest])).toBeCloseTo(0.4, 6)
  })

  it('tests capsule containment for hand penetration', () => {
    expect(insideBodyCapsule([0.05, 0.5, 0], [...hips], [...chest], 0.13)).toBe(true)
    expect(insideBodyCapsule([0.2, 0.5, 0], [...hips], [...chest], 0.13)).toBe(false)
    expect(insideBodyCapsule([0, 0.5, 0.12], [...hips], [...chest], 0.13)).toBe(true)
  })
})
