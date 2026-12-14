import type { VRM } from '@pixiv/three-vrm'
import { useEffect, useRef, useState } from 'react'
import type { Mesh, Object3D, PerspectiveCamera, Scene, WebGLRenderer } from 'three'
import type { GLTF } from 'three/addons/loaders/GLTFLoader.js'

import { createRendererLoopPauseController } from '@/lib/renderer-loop-pause'
import { $petState, type PetInfo, type PetModelAsset } from '@/store/pet'

import { PetSprite } from './pet-sprite'
import { VRM_PET_BONES, type VrmPetBone, type VrmPetRotation, vrmPoseTarget } from './pet-vrm-pose'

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
  pauseWhenUnfocused?: boolean
}

export function PetVrm({ info, model, pauseWhenUnfocused = true }: PetVrmProps) {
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
    let pointerX = 0.5
    let pointerY = 0.5
    let leftArmX = -1
    let rightArmX = 1
    let baseScaleY = 1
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
        const elapsed = now / 1000
        const state = $petState.get()
        const pose = vrmPoseTarget(state, leftArmX, rightArmX)
        const head = bone(vrm, 'head')

        for (const name of VRM_PET_BONES) {
          const node = bone(vrm, name)
          const base = baseRotations.get(name)
          const target = pose[name]

          if (!node || !base) {
            continue
          }

          const wave = state === 'wave' && name === 'rightUpperArm' ? Math.sin(elapsed * 8) * 0.22 : 0
          const targetRotation = target ?? { x: 0, y: 0, z: 0 }
          const gazeX = name === 'head' ? (0.5 - pointerY) * 0.22 : 0
          const gazeY = name === 'head' ? (pointerX - 0.5) * 0.3 : 0
          node.rotation.x += (base.x + targetRotation.x + gazeX - node.rotation.x) * 0.08
          node.rotation.y += (base.y + targetRotation.y + gazeY - node.rotation.y) * 0.08
          node.rotation.z += (base.z + targetRotation.z + wave - node.rotation.z) * 0.08
        }

        if (head) {
          const blink = (elapsed % 4.1) < 0.12 ? 1 - (elapsed % 4.1) / 0.12 : 0
          setExpression(vrm, 'blink', blink)
        }

        setExpression(vrm, 'happy', state === 'wave' || state === 'jump' ? 0.5 : 0)
        setExpression(vrm, 'sad', state === 'failed' ? 0.5 : 0)
        const breathe = 1 + Math.sin(elapsed * 1.3) * 0.008
        vrm.scene.scale.y = baseScaleY * breathe
        vrm.update(1 / MAX_FRAME_RATE)
        renderer.render(scene, camera)
        lastRender = now
      }

      schedule()
    }

    const onPointerMove = (event: PointerEvent) => {
      pointerX = window.innerWidth ? event.clientX / window.innerWidth : 0.5
      pointerY = window.innerHeight ? event.clientY / window.innerHeight : 0.5
    }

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
          scene.add(vrm.scene)
          baseScaleY = vrm.scene.scale.y
          leftArmX = vrm.humanoid.getNormalizedBoneNode('leftLowerArm')?.position.x ?? -1
          rightArmX = vrm.humanoid.getNormalizedBoneNode('rightLowerArm')?.position.x ?? 1
          const idlePose = vrmPoseTarget('idle', leftArmX, rightArmX)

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
      resizeObserver?.disconnect()
      pauseController?.dispose()
      if (vrm) {
        disposeVrmScene(vrm.scene)
      }
      renderer?.dispose()
    }
  }, [currentModel, info.frameH, info.frameW, info.modelRevision, info.scale, pauseWhenUnfocused])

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
