import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { PetInfo, PetModelAsset } from '@/store/pet'

import { PetVrm } from './pet-vrm'

// The VRM scene effect must survive scale changes: the slider updates
// `$petInfo.scale` synchronously, so a scale-dependent effect would dispose
// and reload the whole scene on every drag pixel instead of resizing.
const three = vi.hoisted(() => {
  class Vector3 {
    x = 0
    y = 0
    z = 0

    constructor(x = 0, y = 0, z = 0) {
      this.x = x
      this.y = y
      this.z = z
    }

    set(x: number, y: number, z: number): Vector3 {
      this.x = x
      this.y = y
      this.z = z

      return this
    }
  }

  class Box3 {
    setFromObject(): Box3 {
      return this
    }

    getSize(target: Vector3): Vector3 {
      return target.set(1, 2, 1)
    }

    getCenter(target: Vector3): Vector3 {
      return target.set(0, 1, 0)
    }
  }

  class Object3D {
    rotation = { x: 0, y: 0, z: 0 }
    position = new Vector3()
    children: Object3D[] = []

    add(...objects: Object3D[]): void {
      this.children.push(...objects)
    }

    traverse(callback: (object: Object3D) => void): void {
      callback(this)

      for (const child of this.children) {
        child.traverse(callback)
      }
    }

    updateMatrixWorld(): void {}

    getWorldPosition(target: Vector3): Vector3 {
      return target
    }
  }

  class Scene extends Object3D {}

  class PerspectiveCamera extends Object3D {
    fov: number
    near: number
    far: number

    constructor(fov: number, _aspect: number, near: number, far: number) {
      super()
      this.fov = fov
      this.near = near
      this.far = far
    }

    lookAt(): void {}

    updateProjectionMatrix(): void {}
  }

  class HemisphereLight extends Object3D {}

  class DirectionalLight extends Object3D {}

  class AnimationMixer {
    update(): void {}

    clipAction(): {
      reset: () => void
      play: () => void
      crossFadeTo: () => void
      loop: number
      clampWhenFinished: boolean
      enabled: boolean
    } {
      return {
        clampWhenFinished: false,
        crossFadeTo: () => {},
        enabled: true,
        loop: 0,
        play: () => {},
        reset: () => {}
      }
    }

    stopAllAction(): void {}
  }

  class WebGLRenderer {
    static instances: WebGLRenderer[] = []
    setSizeCalls: Array<[number, number]> = []

    constructor(_options: { canvas: HTMLCanvasElement }) {
      WebGLRenderer.instances.push(this)
    }

    setClearColor(): void {}

    setPixelRatio(): void {}

    setSize(width: number, height: number): void {
      this.setSizeCalls.push([width, height])
    }

    dispose(): void {}

    render(): void {}
  }

  return { Vector3, Box3, Scene, PerspectiveCamera, HemisphereLight, DirectionalLight, AnimationMixer, WebGLRenderer }
})

const loader = vi.hoisted(() => {
  const state = { parseCalls: 0 }

  class GLTFLoader {
    register(): void {}

    parse(_data: ArrayBuffer, _path: string, onLoad: (gltf: { userData: { vrm?: unknown } }) => void): void {
      state.parseCalls += 1
      onLoad({
        userData: {
          vrm: {
            scene: new three.Scene(),
            humanoid: { getNormalizedBoneNode: () => null },
            expressionManager: { getExpression: () => undefined, setValue: () => {} },
            lookAt: { target: null, autoUpdate: true, reset: () => {}, lookAt: () => {} },
            update: () => {}
          }
        }
      })
    }
  }

  return { GLTFLoader, state }
})

vi.mock('three', () => three)
vi.mock('three/addons/loaders/GLTFLoader.js', () => ({ GLTFLoader: loader.GLTFLoader }))
vi.mock('@pixiv/three-vrm', () => ({ VRMLoaderPlugin: class {}, VRMUtils: { rotateVRM0: () => {} } }))
vi.mock('@pixiv/three-vrm-animation', () => ({ createVRMAnimationClip: () => ({}), VRMAnimationLoaderPlugin: class {} }))

const INFO: PetInfo = {
  displayName: 'Boba',
  enabled: true,
  frameH: 208,
  frameW: 192,
  modelRevision: 'rev-1',
  renderer: 'vrm',
  scale: 0.33
}
const MODEL: PetModelAsset = { mime: 'model/gltf-binary', modelBase64: '', modelRevision: 'rev-1', profile: 'default' }

// VRM frames are 0.95 of the sprite frame width (see `petFrameWidth`).
const FRAME_W = 192 * 0.95

describe('PetVrm scale changes', () => {
  beforeEach(() => {
    three.WebGLRenderer.instances = []
    loader.state.parseCalls = 0
    vi.stubGlobal('ResizeObserver', class {
      observe(): void {}
      unobserve(): void {}
      disconnect(): void {}
    })
    // Clip prefetch must never touch the network from a test.
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new Error('offline')
    }))
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('resizes the live scene instead of disposing and reloading it', async () => {
    const { container, rerender } = render(<PetVrm info={INFO} model={MODEL} />)

    await waitFor(() => expect(three.WebGLRenderer.instances.length).toBe(1))
    expect(loader.state.parseCalls).toBe(1)

    rerender(<PetVrm info={{ ...INFO, scale: 0.5 }} model={MODEL} />)
    await act(async () => {})

    // The scene effect must not re-run: one renderer, one model parse.
    expect(three.WebGLRenderer.instances.length).toBe(1)
    expect(loader.state.parseCalls).toBe(1)

    // React still resizes the canvas from the new scale...
    const canvas = container.querySelector('canvas')!
    expect(Number.parseFloat(canvas.style.width)).toBeCloseTo(FRAME_W * 0.5, 5)
    expect(Number.parseFloat(canvas.style.height)).toBeCloseTo(208 * 0.5, 5)

    // ...and the resize path picks up the live CSS size without re-initializing.
    vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
      bottom: 208 * 0.5,
      height: 208 * 0.5,
      left: 0,
      right: FRAME_W * 0.5,
      top: 0,
      width: FRAME_W * 0.5,
      x: 0,
      y: 0,
      toJSON: () => ({})
    } as DOMRect)
    act(() => {
      window.dispatchEvent(new Event('resize'))
    })

    const renderer = three.WebGLRenderer.instances[0]
    expect(renderer.setSizeCalls.at(-1)).toEqual([FRAME_W * 0.5, 208 * 0.5])
    expect(three.WebGLRenderer.instances.length).toBe(1)
  })
})