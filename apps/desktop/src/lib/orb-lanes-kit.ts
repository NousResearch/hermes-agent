import type { OrbRenderer, OrbRendererContribution, OrbState } from '@/lib/orb-renderers'

/**
 * lanes-kit adapter (https://github.com/kvnloo/lanes-kit, MIT).
 *
 * lanes-kit's `mountVoiceOrb(el, { orb, theme, size, state })` returns
 * `{ setState, setLevel?, destroy }` for any orb adapter registered with it
 * (thinking-orbs, ice-orb, jarvis-orb, or your own). This wraps that mount as
 * an `orbs.renderers` contribution. Structural types only: Hermes never imports
 * lanes-kit, the plugin passes its own copy in.
 */

interface LanesKitHandle {
  destroy(): void
  setLevel?(level: number): void
  setState(state: string): void
}

export type LanesKitMountVoiceOrb = (
  el: HTMLElement,
  opts: { orb?: string; size?: number; state?: string; theme?: string }
) => LanesKitHandle

/** The call-state names lanes-kit's orbs know. */
export const LANES_KIT_STATE: Readonly<Record<OrbState, string>> = {
  idle: 'idle',
  listening: 'listening',
  speaking: 'speaking',
  thinking: 'thinking',
  tool: 'working'
}

export interface LanesKitOrbOptions {
  label?: string
  /** A name registered with lanes-kit's `registerOrbAdapter`. */
  orb?: string
  theme?: string
}

export function lanesKitOrb(
  mountVoiceOrb: LanesKitMountVoiceOrb,
  options: LanesKitOrbOptions = {}
): OrbRendererContribution {
  return {
    label: options.label,
    mount(el, { level, size, state }) {
      // lanes-kit frames an orb with room for its glow, so the frame is wider than `size`. Centre it on
      // the slot and let the glow overlap, rather than letting the frame resize the row.
      const host = el.ownerDocument.createElement('span')

      // The mask feathers the frame's edge, so a glow that fills its square does not show as a tile.
      host.style.cssText =
        'position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);pointer-events:none;line-height:0;' +
        'mask-image:radial-gradient(closest-side,#000 70%,transparent 100%);' +
        '-webkit-mask-image:radial-gradient(closest-side,#000 70%,transparent 100%)'
      el.style.position = 'relative'
      el.append(host)

      const handle = mountVoiceOrb(host, {
        orb: options.orb,
        size,
        state: LANES_KIT_STATE[state],
        theme: options.theme
      })

      handle.setLevel?.(level)

      const renderer: OrbRenderer = {
        destroy: () => {
          handle.destroy()
          host.remove()
        },
        setLevel: value => handle.setLevel?.(value),
        setState: next => handle.setState(LANES_KIT_STATE[next])
      }

      return renderer
    }
  }
}
