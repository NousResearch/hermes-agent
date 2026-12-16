import type { VRM } from '@pixiv/three-vrm'
import { useEffect, useRef, useState } from 'react'
import { type Mesh, type MeshBasicMaterial, type Object3D, type PerspectiveCamera, type Scene, Vector3, type WebGLRenderer } from 'three'
import type { GLTF } from 'three/addons/loaders/GLTFLoader.js'

import { createRendererLoopPauseController } from '@/lib/renderer-loop-pause'
import { $petState, type PetInfo, type PetModelAsset, type PetState } from '@/store/pet'

import { PetSprite } from './pet-sprite'
import { BLINK_DURATION_SECONDS, blinkWeight, boundedSimulationDelta, completionGestureWeight, dampingFactor, gazeFromPointer, headGazeRotation, nextBlinkDelay, type PetDragMotion, setCameraGazeTarget, spineGazeRotation, vrmPetPoseAt } from './pet-vrm-animation'
import { type ArmSigns, createPetLiveness } from './pet-vrm-liveness'
import { insideBodyCapsule, VRM_PET_BONES, type VrmPetBone, type VrmPetRotation } from './pet-vrm-pose'

const MAX_FRAME_RATE = 30

function decodeBase64(value: string): ArrayBuffer {
  const binary = atob(value)
  const bytes = new Uint8Array(binary.length)

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index)
  }

  return bytes.buffer
}

function bone(vrm: VRM, name: VrmPetBone): Object3D | null {
  return vrm.humanoid.getNormalizedBoneNode(name) ?? null
}

function setExpression(vrm: VRM, name: string, value: number): void {
  const manager = vrm.expressionManager

  if (manager?.getExpression(name)) {
    manager.setValue(name, value)
  }
}

function disposeVrmScene(scene: Object3D): void {
  scene.traverse(object => {
    if (!('isMesh' in object) || !object.isMesh) {
      return
    }

    const mesh = object as Mesh
    mesh.geometry.dispose()
    for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      for (const value of Object.values(material)) {
        if (value && typeof value === 'object' && 'isTexture' in value && value.isTexture && 'dispose' in value && typeof value.dispose === 'function') {
          value.dispose()
        }
      }
      material.dispose()
    }
  })
}

interface PetVrmProps {
  info: PetInfo
  model: PetModelAsset | null
  dragMotion?: PetDragMotion
  pauseWhenUnfocused?: boolean
}

export function PetVrm({ info, model, dragMotion, pauseWhenUnfocused = false }: PetVrmProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [ready, setReady] = useState(false)
  const [failed, setFailed] = useState(false)
  const currentModel = model?.modelRevision === info.modelRevision ? model : null

  // The animation callback reads the current atom per frame; it intentionally does not mirror it into React state.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- renderer reads live state directly.
  useEffect(() => {
    const canvas = canvasRef.current

    if (!canvas || !currentModel || !info.modelRevision) {
      setReady(false)
      setFailed(false)

      return
    }

    let stopped = false
    let raf = 0
    let lastRender = 0
    let lastTick: number | null = null
    let elapsed = 0
    let stateStartedAt = 0
    let previousState: PetState | null = null
    let gazeTarget = { x: 0, y: 0 }
    let gaze = { x: 0, y: 0 }
    let blinkStartedAt: number | null = null
    let nextBlinkAt = nextBlinkDelay(Math.random)
    let happyValue = 0
    let sadValue = 0
    let leftArmX = -1
    let rightArmX = 1
    let armSigns: ArmSigns = { left: -1, right: 1 }
    const liveness = createPetLiveness()
    let lookAtPosition: Vector3 | null = null
    let lookAtDistance = 3.4
    let vrm: VRM | null = null
    let renderer: WebGLRenderer | null = null
    let pauseController: ReturnType<typeof createRendererLoopPauseController> | null = null
    let resizeObserver: ResizeObserver | null = null
    const sceneRef: { current: Scene | null } = { current: null }
    const cameraRef: { current: PerspectiveCamera | null } = { current: null }
    const baseRotations = new Map<VrmPetBone, VrmPetRotation>()
    const scale = info.scale ?? 0.33
    const width = (info.frameW ?? 192) * scale
    const height = (info.frameH ?? 208) * scale

    setReady(false)
    setFailed(false)

    const schedule = () => {
      if (!stopped && !raf && !(pauseController?.isPaused() ?? document.visibilityState === 'hidden')) {
        raf = requestAnimationFrame(tick)
      }
    }

    const resize = () => {
      if (!renderer || !canvas) {
        return
      }

      const ratio = Math.min(2, Math.max(1, window.devicePixelRatio || 1))
      renderer.setPixelRatio(ratio)
      renderer.setSize(Math.max(1, width), Math.max(1, height), false)
    }

    const tick = (now: number) => {
      raf = 0

      const scene = sceneRef.current
      const camera = cameraRef.current

      if (stopped || !renderer || !vrm || !scene || !camera || (pauseController?.isPaused() ?? document.visibilityState === 'hidden')) {
        return
      }

      if (now - lastRender >= 1000 / MAX_FRAME_RATE) {
        const delta = lastTick === null ? 1 / MAX_FRAME_RATE : boundedSimulationDelta((now - lastTick) / 1000)
        lastTick = now
        elapsed += delta
        const state = $petState.get()

        if (state !== previousState) {
          previousState = state
          stateStartedAt = elapsed
        }

        const pose = vrmPetPoseAt(state, leftArmX, rightArmX, elapsed - stateStartedAt, elapsed)
        const vitality = liveness.frame(elapsed, state, armSigns)
        const drag = dragMotion?.update(now, delta)
        const smoothing = dampingFactor(delta, 9)
        const pointerGazeX = Math.max(-1, Math.min(1, gazeTarget.x + vitality.gazeBias.x))
        const pointerGazeY = Math.max(-1, Math.min(1, gazeTarget.y + vitality.gazeBias.y))
        gaze.x += (pointerGazeX - gaze.x) * smoothing
        gaze.y += (pointerGazeY - gaze.y) * smoothing
        const headGaze = headGazeRotation(gaze)
        const spineGaze = spineGazeRotation(gaze)

        for (const name of VRM_PET_BONES) {
          const node = bone(vrm, name)
          const base = baseRotations.get(name)
          const target = pose[name]
          const vital = vitality.pose[name]

          if (!node || !base) {
            continue
          }

          const targetRotation = target ?? { x: 0, y: 0, z: 0 }
          const vitalRotation = vital ?? { x: 0, y: 0, z: 0 }
          const gazeX = name === 'head' ? headGaze.x : 0
          const gazeY = name === 'head' ? headGaze.y : name === 'spine' ? spineGaze.y : 0
          const dragX = name === 'hips' ? (drag?.y ?? 0) * 0.12 : 0
          const dragZ = name === 'hips' ? (drag?.x ?? 0) * 0.2 : name === 'spine' ? -(drag?.x ?? 0) * 0.08 : 0
          node.rotation.x += (base.x + targetRotation.x + vitalRotation.x + gazeX + dragX - node.rotation.x) * smoothing
          node.rotation.y += (base.y + targetRotation.y + vitalRotation.y + gazeY - node.rotation.y) * smoothing
          node.rotation.z += (base.z + targetRotation.z + vitalRotation.z + dragZ - node.rotation.z) * smoothing
        }

        if (blinkStartedAt === null && elapsed >= nextBlinkAt) {
          blinkStartedAt = elapsed
        }

        const blink = blinkStartedAt === null ? 0 : blinkWeight(elapsed, blinkStartedAt)
        setExpression(vrm, 'blink', blink)

        if (blinkStartedAt !== null && elapsed - blinkStartedAt > BLINK_DURATION_SECONDS) {
          blinkStartedAt = null
          nextBlinkAt = elapsed + nextBlinkDelay(Math.random)
        }

        if (vrm.lookAt && lookAtPosition) {
          if (Math.abs(gaze.x) + Math.abs(gaze.y) < 0.001) {
            vrm.lookAt.reset()
          } else {
            setCameraGazeTarget(lookAtPosition, camera, lookAtDistance, gaze)
            vrm.lookAt.lookAt(lookAtPosition)
          }
        }

        const gesture = completionGestureWeight(state, elapsed - stateStartedAt)
        happyValue += ((state === 'wave' || state === 'jump' ? gesture * 0.5 : 0) - happyValue) * smoothing
        sadValue += ((state === 'failed' ? 0.5 : 0) - sadValue) * smoothing
        setExpression(vrm, 'happy', happyValue)
        setExpression(vrm, 'sad', sadValue)
        vrm.update(delta)

        if (collisionDebug && debugMarkers && vrm) {
          const vrmNow: VRM = vrm

          vrmNow.scene.updateMatrixWorld(true)
          const worldOf = (name: VrmPetBone): [number, number, number] => {
            const node = bone(vrmNow, name)
            const v = new Vector3()

            node?.getWorldPosition(v)

            return [v.x, v.y, v.z]
          }

          const hips = worldOf('hips')
          const chest = worldOf('chest')
          const left = worldOf('leftHand')
          const right = worldOf('rightHand')
          const leftInside = insideBodyCapsule(left, hips, chest, 0.13)
          const rightInside = insideBodyCapsule(right, hips, chest, 0.13)

          const leftMat = debugMarkers.left.material as MeshBasicMaterial
          const rightMat = debugMarkers.right.material as MeshBasicMaterial

          debugMarkers.left.position.set(left[0], left[1], left[2])
          debugMarkers.right.position.set(right[0], right[1], right[2])
          leftMat.color.set(leftInside ? 0xff3355 : 0x00ff88)
          rightMat.color.set(rightInside ? 0xff3355 : 0x00ff88)
          debugMarkers.capsule.position.set((hips[0] + chest[0]) / 2, (hips[1] + chest[1]) / 2, (hips[2] + chest[2]) / 2)

          const ids = liveness.activeBehaviorIds().join('+')

          if (ids !== lastDebugIds) {
            lastDebugIds = ids
            console.log('[vrm-collisions] active:', ids || '(none)')
          }

          // Name the culprit at the moment of penetration, not after the fact.
          if ((leftInside && !prevLeftInside) || (rightInside && !prevRightInside)) {
            console.warn('[vrm-collisions] PENETRATION during:', ids || '(none)')
          }

          prevLeftInside = leftInside
          prevRightInside = rightInside
        }

        renderer.render(scene, camera)
        lastRender = now
      }

      schedule()
    }

    const onPointerMove = (event: PointerEvent) => {
      gazeTarget = gazeFromPointer(canvas.getBoundingClientRect(), { width: window.innerWidth, height: window.innerHeight }, event.clientX, event.clientY)
    }

    const resetGaze = () => {
      gazeTarget = { x: 0, y: 0 }
    }

    // Collision debug view (?vrmCollisions=1): sphere markers on the hands,
    // red while a hand is inside the torso capsule; wireframe capsule shows the
    // body volume. Zero cost when the flag is absent.
    const collisionDebug = typeof window !== 'undefined' && window.location.search.includes('vrmCollisions=1')
    let debugMarkers: { left: Mesh; right: Mesh; capsule: Mesh } | null = null
    let lastDebugIds = ''
    let prevLeftInside = false
    let prevRightInside = false

    const initialize = async () => {
      try {
        const [THREE, { GLTFLoader }, { VRMLoaderPlugin, VRMUtils }] = await Promise.all([
          import('three'),
          import('three/addons/loaders/GLTFLoader.js'),
          import('@pixiv/three-vrm')
        ])

        if (stopped) {
          return
        }

        const scene = new THREE.Scene()
        const camera = new THREE.PerspectiveCamera(28, width / height, 0.1, 50)
        lookAtPosition = new THREE.Vector3()
        camera.position.set(0, 0.78, 3.4)
        scene.add(new THREE.HemisphereLight(0xffffff, 0x7d8290, 2.1))
        const keyLight = new THREE.DirectionalLight(0xffffff, 1.6)
        keyLight.position.set(-1.5, 2, 3)
        scene.add(keyLight)
        renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, canvas, powerPreference: 'low-power' })
        renderer.setClearColor(0x000000, 0)
        sceneRef.current = scene
        cameraRef.current = camera
        resize()

        const loader = new GLTFLoader()
        loader.register(parser => new VRMLoaderPlugin(parser))
        loader.parse(decodeBase64(currentModel.modelBase64), '', (gltf: GLTF) => {
          if (stopped) {
            disposeVrmScene(gltf.scene)

            return
          }

          const loaded = gltf.userData.vrm as VRM | undefined

          if (!loaded) {
            disposeVrmScene(gltf.scene)
            setFailed(true)
            renderer?.dispose()
            renderer = null

            return
          }

          vrm = loaded
          VRMUtils.rotateVRM0(vrm)
          if (vrm.lookAt) {
            vrm.lookAt.target = null
            vrm.lookAt.autoUpdate = false
          }
          scene.add(vrm.scene)
          if (collisionDebug) {
            const sphere = () =>
              new THREE.Mesh(new THREE.SphereGeometry(0.035, 12, 12), new THREE.MeshBasicMaterial({ color: 0x00ff88 }))

            debugMarkers = {
              left: sphere(),
              right: sphere(),
              capsule: new THREE.Mesh(
                new THREE.CapsuleGeometry(0.13, 0.5, 4, 12),
                new THREE.MeshBasicMaterial({ color: 0xff3355, wireframe: true, transparent: true, opacity: 0.3 })
              )
            }
            scene.add(debugMarkers.left, debugMarkers.right, debugMarkers.capsule)
          }
          leftArmX = vrm.humanoid.getNormalizedBoneNode('leftLowerArm')?.position.x ?? -1
          rightArmX = vrm.humanoid.getNormalizedBoneNode('rightLowerArm')?.position.x ?? 1
          armSigns = { left: Math.sign(leftArmX) || -1, right: Math.sign(rightArmX) || 1 }
          const idlePose = vrmPetPoseAt('idle', leftArmX, rightArmX, 0, 0)

          for (const name of VRM_PET_BONES) {
            const node = bone(vrm, name)

            if (node) {
              baseRotations.set(name, { x: node.rotation.x, y: node.rotation.y, z: node.rotation.z })
              const target = idlePose[name]

              if (target) {
                node.rotation.set(node.rotation.x + target.x, node.rotation.y + target.y, node.rotation.z + target.z)
              }
            }
          }

          vrm.update(0)
          vrm.scene.updateMatrixWorld(true)
          const bounds = new THREE.Box3().setFromObject(vrm.scene)
          const size = bounds.getSize(new THREE.Vector3())
          const center = bounds.getCenter(new THREE.Vector3())
          const frameHeight = Math.max(size.y, size.x / camera.aspect, size.z)

          if (Number.isFinite(frameHeight) && frameHeight > 0) {
            const distance = (frameHeight * 0.6) / Math.tan((camera.fov * Math.PI) / 360)
            lookAtDistance = distance
            camera.position.set(center.x, center.y, center.z + distance)
            camera.lookAt(center)
            camera.near = Math.max(0.01, distance - frameHeight)
            camera.far = distance + frameHeight * 2
            camera.updateProjectionMatrix()
          }

          resizeObserver = new ResizeObserver(resize)
          resizeObserver.observe(canvas)
          window.addEventListener('resize', resize)
          window.addEventListener('pointermove', onPointerMove, { passive: true })
          document.addEventListener('pointerleave', resetGaze)
          window.addEventListener('blur', resetGaze)
          pauseController = createRendererLoopPauseController(schedule, { pauseWhenUnfocused })
          setReady(true)
          schedule()
        }, () => {
          if (!stopped) {
            setFailed(true)
            renderer?.dispose()
            renderer = null
          }
        })
      } catch (error) {
        if (!stopped) {
          console.warn('Could not initialize VRM pet renderer', error)
          setFailed(true)
          renderer?.dispose()
          renderer = null
        }
      }
    }

    void initialize()

    return () => {
      stopped = true
      if (raf) {
        cancelAnimationFrame(raf)
      }
      window.removeEventListener('resize', resize)
      window.removeEventListener('pointermove', onPointerMove)
      document.removeEventListener('pointerleave', resetGaze)
      window.removeEventListener('blur', resetGaze)
      resizeObserver?.disconnect()
      pauseController?.dispose()
      dragMotion?.reset()
      if (vrm) {
        disposeVrmScene(vrm.scene)
      }
      renderer?.dispose()
    }
  }, [currentModel, dragMotion, info.frameH, info.frameW, info.modelRevision, info.scale, pauseWhenUnfocused])

  if (failed && !info.spritesheetBase64) {
    return null
  }

  const width = (info.frameW ?? 192) * (info.scale ?? 0.33)
  const height = (info.frameH ?? 208) * (info.scale ?? 0.33)

  return (
    <div style={{ height, lineHeight: 0, position: 'relative', width }}>
      {info.spritesheetBase64 && !ready && <PetSprite info={info} pauseWhenUnfocused={pauseWhenUnfocused} />}
      {!failed && (
        <canvas
          aria-label={`${info.displayName ?? 'VRM pet'} 3D avatar`}
          ref={canvasRef}
          style={{ height, left: 0, pointerEvents: 'none', position: 'absolute', top: 0, width }}
        />
      )}
    </div>
  )
}
