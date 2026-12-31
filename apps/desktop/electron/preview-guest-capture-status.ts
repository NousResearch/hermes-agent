/**
 * What `navigator.permissions.query` says about the camera and microphone in an
 * in-app Browser page. Electron's check hook can only answer yes or no, so a
 * page that could still ask reads "denied", tells the user they blocked it, and
 * never asks. This puts the browser's third answer, "prompt", back.
 *
 * It only reports: preview-guest-permissions.ts decides every real request, and
 * nothing here can change what it decided. Bundled into the guest preload, so no
 * Electron or Node imports.
 */

export const CAPTURE_STATE_CHANNEL = 'hermes:preview-capture-state'
export const CAPTURE_CHANGED_CHANNEL = 'hermes:preview-capture-changed'

export type CaptureName = 'camera' | 'microphone'
export type CaptureState = 'denied' | 'granted' | 'prompt'

interface MainWorldBridge {
  executeInMainWorld(script: { args?: unknown[]; func: (...args: never[]) => unknown }): unknown
}

export interface CaptureStatusHost {
  /** This frame's own state, as main sees it. */
  ask: (name: CaptureName) => Promise<CaptureState>
  /** Some page's answer changed; whether it matters here is asked again. */
  onChanged: (listener: () => void) => void
}

/** Runs in the preload, before the page's first script. */
export function installCaptureStatus(bridge: MainWorldBridge, { ask, onChanged }: CaptureStatusHost): void {
  // Serialized into the page's world, so it may use only its arguments. A nested function must be a
  // method or an inline argument: the bundler wraps any other kind in a helper that does not exist there.
  bridge.executeInMainWorld({
    args: [ask, onChanged],
    func: (askMain: CaptureStatusHost['ask'], listen: CaptureStatusHost['onChanged']) => {
      const query =
        typeof Permissions === 'undefined' ? undefined : Object.getOwnPropertyDescriptor(Permissions.prototype, 'query')

      if (!query) {
        return
      }

      // Weak, as in Chromium: a status lives as long as the page holds it or listens to it.
      const tracked = new Set<{ name: CaptureName; state?: CaptureState; status: WeakRef<PermissionStatus> }>()
      let listening = false

      const tools = {
        async correct(answer: Promise<PermissionStatus>, name: CaptureName) {
          const status = await answer
          const entry = { name, state: undefined as CaptureState | undefined, status: new WeakRef(status) }

          if (!listening) {
            listening = true
            listen(() => void tools.refresh())
          }

          tracked.add(entry)

          try {
            entry.state = await askMain(name)
          } catch {
            // Not a Browser tab (a popup): Chromium's own answer stands.
            tracked.delete(entry)

            return status
          }

          return Object.defineProperty(status, 'state', {
            configurable: true,
            enumerable: true,
            get() {
              return entry.state
            }
          })
        },
        async refresh() {
          for (const entry of tracked) {
            const status = entry.status.deref()

            if (!status) {
              tracked.delete(entry)
              continue
            }

            const state = await askMain(entry.name)

            // Without a state, its first answer is still on the way, and newer than this.
            if (entry.state && state !== entry.state) {
              entry.state = state
              status.dispatchEvent(new Event('change'))
            }
          }
        }
      }

      // A proxy keeps the function's name, length and native look, and passes on errors as they are.
      Object.defineProperty(Permissions.prototype, 'query', {
        ...query,
        value: new Proxy(query.value as Permissions['query'], {
          apply(original, permissions, args: Parameters<Permissions['query']>) {
            const answer = Reflect.apply(original, permissions, args)
            let name: unknown

            try {
              name = args[0]?.name
            } catch {
              // The original met the same error, and its promise says so.
            }

            return name === 'camera' || name === 'microphone' ? tools.correct(answer, name) : answer
          }
        })
      })
    }
  })
}
