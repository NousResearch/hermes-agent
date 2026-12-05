/// <reference types="vite/client" />

// @novnc/novnc ships no typings (its export is core/rfb.js); the surface the Bot Screen pane uses.
// Declared here because `apps/desktop/src/**/*.d.ts` is gitignored except for the allowlisted files,
// and an ambient `declare module` only works in a script-scoped (import-free) declaration file.
declare module '@novnc/novnc' {
  export default class RFB {
    constructor(
      target: HTMLElement,
      urlOrChannel: string | WebSocket | RTCDataChannel,
      options?: Record<string, unknown>
    )
    viewOnly: boolean
    scaleViewport: boolean
    resizeSession: boolean
    focusOnClick: boolean
    background: string
    qualityLevel: number
    compressionLevel: number
    addEventListener(type: string, listener: (event: CustomEvent) => void): void
    removeEventListener(type: string, listener: (event: CustomEvent) => void): void
    disconnect(): void
    focus(): void
    blur(): void
    clipboardPasteFrom(text: string): void
  }
}

// Bundled SDK-consumer plugins stay plain JS so they also load through the runtime plugin door.
declare module '*/plugins/pipedream-apps/plugin.js' {
  import type { HermesPlugin } from '@/contrib/plugin'
  const plugin: HermesPlugin
  export default plugin
}

declare module '*/plugins/knowledge-base/plugin.js' {
  import type { HermesPlugin } from '@/contrib/plugin'
  const plugin: HermesPlugin
  export default plugin
}
