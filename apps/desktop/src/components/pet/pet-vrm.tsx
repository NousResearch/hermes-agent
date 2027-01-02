import type { VRM } from '@pixiv/three-vrm'
import { createVRMAnimationClip, type VRMAnimation, VRMAnimationLoaderPlugin } from '@pixiv/three-vrm-animation'
import { useEffect, useRef, useState } from 'react'
import { type AnimationAction, type AnimationMixer, LoopOnce, LoopRepeat, type Mesh, type MeshBasicMaterial, type Object3D, type PerspectiveCamera, type Scene, Vector3, type WebGLRenderer } from 'three'
import type { GLTF } from 'three/addons/loaders/GLTFLoader.js'

import { ErrorBanner } from '@/components/ui/error-state'
import { translateNow } from '@/i18n'
import { createRendererLoopPauseController } from '@/lib/renderer-loop-pause'
import { $petRoamDir, $petState, petFrameWidth, type PetInfo, type PetModelAsset, type PetState } from '@/store/pet'

import { PetSprite } from './pet-sprite'
import { BLINK_DURATION_SECONDS, blinkWeight, boundedSimulationDelta, completionGestureWeight, dampingFactor, gazeFromPointer, headGazeRotation, nextBlinkDelay, type PetDragMotion, setCameraGazeTarget, setPetRoamYaw, spineGazeRotation, vrmPetPoseAt } from './pet-vrm-animation'
import { CLIP_POOLS, clipUrl, createClipScheduler } from './pet-vrm-clips'
import { type ArmSigns, createPetLiveness } from './pet-vrm-liveness'
import { insideBodyCapsule, VRM_PET_BONES, type VrmPetBone, type VrmPetRotation } from './pet-vrm-pose'

const MAX_FRAME_RATE = 30
// Roam walks her in profile: free walk cycles are treadmills (walk-in-place),
// so lateral travel reads as walking only when the rig faces the travel
// direction. Sign is the yaw handedness; flip if the profile ends up backwards.
const ROAM_FACING_YAW_SIGN = 1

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
  const frameWidth = petFrameWidth(info)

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
    let roamYaw = 0
    let baseYaw = 0
    const liveness = createPetLiveness()
    // VRMA clip layer (Path 2): state clips from the Shapeweld CC0 set.
    const clipScheduler = createClipScheduler(Math.random)
    const clipActions = new Map<string, AnimationAction>()
    let mixer: AnimationMixer | null = null
    let currentAction: AnimationAction | null = null
    let currentCueId: string | null = null
    let currentCueOneShot = false
    let lookAtPosition: Vector3 | null = null
    let lookAtDistance = 3.4
    let vrm: VRM | null = null
    let renderer: WebGLRenderer | null = null
    let pauseController: ReturnType<typeof createRendererLoopPauseController> | null = null
    let resizeObserver: ResizeObserver | null = null
    const sceneRef: { current: Scene | null } = { current: null }
    const cameraRef: { current: PerspectiveCamera | null } = { current: null }
    const baseRotations = new Map<VrmPetBone, VrmPetRotation>()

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

      // Read the live CSS size: React resizes the canvas from `info.scale` on
      // every render, and the ResizeObserver below fires when it changes, so a
      // scale drag resizes the drawing buffer instead of re-running this effect.
      const ratio = Math.min(2, Math.max(1, window.devicePixelRatio || 1))
      const rect = canvas.getBoundingClientRect()
      renderer.setPixelRatio(ratio)
      renderer.setSize(Math.max(1, rect.width), Math.max(1, rect.height), false)
    }

    const playCue = (clipId: string): void => {
      const action = clipActions.get(clipId)

      if (!action || !mixer) {
        return
      }

      action.reset()
      action.loop = currentCueOneShot ? LoopOnce : LoopRepeat
      action.clampWhenFinished = currentCueOneShot
      action.enabled = true
      action.play()

      if (currentAction && currentAction !== action) {
        currentAction.crossFadeTo(action, 0.9, false)
      }

      currentAction = action
    }

    // Best-effort clip fetch; the procedural layer stays as the fallback when
    // a clip is missing or the network is down.
    const ensureClip = async (clipId: string): Promise<void> => {
      if (clipActions.has(clipId) || !vrm) {
        return
      }

      try {
        const response = await fetch(clipUrl(clipId))

        if (!response.ok || stopped) {
          return
        }

        const buffer = await response.arrayBuffer()
        const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js')
        const loader = new GLTFLoader()

        loader.register(parser => new VRMAnimationLoaderPlugin(parser))
        loader.parse(buffer, '', (gltf: GLTF) => {
          if (stopped || !vrm || !mixer) {
            return
          }

          const animations = (gltf.userData as { vrmAnimations?: VRMAnimation[] }).vrmAnimations
          const animation = animations?.[0]

          if (!animation) {
            return
          }

          clipActions.set(clipId, mixer.clipAction(createVRMAnimationClip(animation, vrm as unknown as Parameters<typeof createVRMAnimationClip>[1])))

          if (currentCueId === clipId) {
            playCue(clipId)
          }
        })
      } catch {
        // Ignored on purpose: missing clips must never break the pet.
      }
    }

    const preloadPool = (state: PetState): void => {
      const pool = CLIP_POOLS[state]

      for (const clipId of [...pool.loop, ...(pool.rare ?? [])]) {
        void ensureClip(clipId)
      }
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
          clipScheduler.setState(state, elapsed)
          preloadPool(state)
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
          const gazeY = name === 'spine' ? spineGaze.y : 0
          const dragX = name === 'hips' ? (drag?.y ?? 0) * 0.12 : 0
          const dragZ = name === 'hips' ? (drag?.x ?? 0) * 0.2 : name === 'spine' ? -(drag?.x ?? 0) * 0.08 : 0
          node.rotation.x += (base.x + targetRotation.x + vitalRotation.x + dragX - node.rotation.x) * smoothing
          node.rotation.y += (base.y + targetRotation.y + vitalRotation.y + gazeY - node.rotation.y) * smoothing
          node.rotation.z += (base.z + targetRotation.z + vitalRotation.z + dragZ - node.rotation.z) * smoothing
        }

        const cue = clipScheduler.update(elapsed)

        if (cue && cue.clipId !== currentCueId) {
          currentCueId = cue.clipId
          currentCueOneShot = cue.oneShot
          playCue(cue.clipId)
        }

        if (mixer) {
          mixer.update(delta)
        }

        // Cursor reaction is one additive layer on top of whatever wrote the
        // head last (clip track or procedural pose), so it survives clip playback.
        {
          const head = bone(vrm, 'head')

          if (head) {
            head.rotation.x += headGaze.x
            head.rotation.y += headGaze.y
          }
        }

        // Roam travel: face the rig into the travel direction so the treadmill
        // walk cycle strides along screen X; ease back to front-facing at rest.
        {
          const roamYawTarget = $petRoamDir.get() * ROAM_FACING_YAW_SIGN * Math.PI * 0.5

          roamYaw += (roamYawTarget - roamYaw) * smoothing
          setPetRoamYaw(vrm.scene, baseYaw, roamYaw)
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
        // Aspect is scale-invariant (both dimensions scale together), so the
        // camera never needs updating when the scale slider moves.
        const camera = new THREE.PerspectiveCamera(28, frameWidth / (info.frameH ?? 208), 0.1, 50)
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
          baseYaw = vrm.scene.rotation.y
          mixer = new THREE.AnimationMixer(vrm.scene)
          preloadPool($petState.get())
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
          // Trim horizontal space without moving the camera back or shrinking the avatar.
          const framingAspect = (info.frameW ?? 192) / (info.frameH ?? 208)
          const frameHeight = Math.max(size.y, size.x / framingAspect, size.z)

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
      mixer?.stopAllAction()
      mixer = null
      currentAction = null
      clipActions.clear()
      dragMotion?.reset()
      if (vrm) {
        disposeVrmScene(vrm.scene)
      }
      renderer?.dispose()
    }
  }, [currentModel, dragMotion, frameWidth, info.frameH, info.frameW, info.modelRevision, pauseWhenUnfocused])

  const width = frameWidth * (info.scale ?? 0.33)
  const height = (info.frameH ?? 208) * (info.scale ?? 0.33)

  return (
    <div style={{ height, lineHeight: 0, position: 'relative', width }}>
      {info.spritesheetBase64 && !ready && <PetSprite info={info} pauseWhenUnfocused={pauseWhenUnfocused} />}
      {failed && !info.spritesheetBase64 && (
        <div
          className="w-48 rounded-xl bg-background shadow-nous"
          role="alert"
          style={{ bottom: 0, left: '50%', position: 'absolute', transform: 'translateX(-50%)' }}
        >
          <ErrorBanner>{translateNow('settings.appearance.pet.renderFailed')}</ErrorBanner>
        </div>
      )}
      {/* Keep the canvas mounted so selecting another model can initialize a fresh renderer. */}
      <canvas
        aria-label={`${info.displayName ?? 'VRM pet'} 3D avatar`}
        ref={canvasRef}
        style={{ display: failed ? 'none' : undefined, height, left: 0, pointerEvents: 'none', position: 'absolute', top: 0, width }}
      />
    </div>
  )
}
