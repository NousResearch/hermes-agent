import { type Mock, vi } from 'vitest'

export interface FakeAnimationCall {
  animation: Animation
  cancel: Mock
  element: Element
  finish: () => void
  keyframes: Keyframe[]
  options: KeyframeAnimationOptions
}

export class FakeAnimations {
  readonly calls: FakeAnimationCall[] = []

  install() {
    const calls = this.calls

    Object.defineProperty(Element.prototype, 'animate', {
      configurable: true,
      writable: true,
      value: function (
        this: Element,
        keyframes: Keyframe[] | PropertyIndexedKeyframes,
        options?: number | KeyframeAnimationOptions
      ) {
        const { promise, reject, resolve } = Promise.withResolvers<void>()
        promise.catch(() => {})
        const cancel = vi.fn(() => reject(new Error('cancelled')))
        const animation = { cancel, finished: promise } as unknown as Animation

        calls.push({
          animation,
          cancel,
          element: this,
          finish: resolve,
          keyframes: (Array.isArray(keyframes) ? keyframes : [keyframes]) as Keyframe[],
          options: typeof options === 'number' ? { duration: options } : (options ?? {})
        })

        return animation
      }
    })
  }

  finishAll() {
    for (const call of this.calls) {
      call.finish()
    }
  }
}
