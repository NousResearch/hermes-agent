import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { PetInfo, PetModelAsset } from '@/store/pet'

import { PetVrm } from './pet-vrm'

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

  class WebGLRenderer {
    static instances: WebGLRenderer[] = []

    constructor(_options: { canvas: HTMLCanvasElement }) {
      WebGLRenderer.instances.push(this)
    }

    setClearColor(): void {}

    setPixelRatio(): void {}

    setSize(): void {}

    dispose(): void {}

    render(): void {}
  }

  return { Vector3, Scene, PerspectiveCamera, HemisphereLight, DirectionalLight, WebGLRenderer }
})

const loader = vi.hoisted(() => {
  const state: { mode: 'parse-error' | 'missing-vrm' | 'init-error' | 'pending'; parseCalls: number } = {
    mode: 'parse-error',
    parseCalls: 0
  }

  class GLTFLoader {
    register(): void {}

    parse(
      _data: ArrayBuffer,
      _path: string,
      onLoad: (gltf: { scene: InstanceType<typeof three.Scene>; userData: { vrm?: unknown } }) => void,
      onError: (error: Error) => void
    ): void {
      state.parseCalls += 1
      if (state.mode === 'init-error') {
        throw new Error('VRM initialization failed')
      }
      if (state.mode === 'missing-vrm') {
        onLoad({ scene: new three.Scene(), userData: {} })
      }
      if (state.mode === 'parse-error') {
        onError(new Error('VRM parse failed'))
      }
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

describe('PetVrm render failure', () => {
  beforeEach(() => {
    three.WebGLRenderer.instances = []
    loader.state.mode = 'parse-error'
    loader.state.parseCalls = 0
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it.each(['parse-error', 'missing-vrm', 'init-error'] as const)(
    'shows recovery guidance without a notification host after %s',
    async mode => {
      loader.state.mode = mode
      const warn = mode === 'init-error' ? vi.spyOn(console, 'warn').mockImplementation(() => {}) : null
      const { findByRole, getByLabelText } = render(<PetVrm info={INFO} model={MODEL} />)

      const alert = await findByRole('alert')

      expect(alert.textContent).toBe('Could not display the pet. Pick a different pet in Settings.')
      expect(getComputedStyle(alert).display).not.toBe('none')
      expect(getByLabelText('Boba 3D avatar').style.display).toBe('none')
      if (warn) {
        expect(warn).toHaveBeenCalledWith('Could not initialize VRM pet renderer', expect.any(Error))
      }
    }
  )

  it('keeps the sprite fallback instead of showing an error', async () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
    const { getByLabelText, queryByRole } = render(<PetVrm info={{ ...INFO, spritesheetBase64: 'ZmFrZQ==' }} model={MODEL} />)

    await waitFor(() => expect(getByLabelText('Boba 3D avatar').style.display).toBe('none'))

    expect(getByLabelText('Boba pet').tagName).toBe('CANVAS')
    expect(queryByRole('alert')).toBeNull()
  })

  it('initializes a newly selected model after a failure', async () => {
    const { findByRole, getByLabelText, queryByRole, rerender } = render(<PetVrm info={INFO} model={MODEL} />)

    await findByRole('alert')
    loader.state.mode = 'pending'
    rerender(<PetVrm info={{ ...INFO, modelRevision: 'rev-2' }} model={{ ...MODEL, modelRevision: 'rev-2' }} />)

    await waitFor(() => expect(loader.state.parseCalls).toBe(2))

    expect(queryByRole('alert')).toBeNull()
    expect(getByLabelText('Boba 3D avatar').style.display).not.toBe('none')
  })
})