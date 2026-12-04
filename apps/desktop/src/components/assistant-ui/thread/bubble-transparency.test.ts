import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

// Settings → Appearance → Message Bubble transparency paints ONE root variable,
// `--user-bubble-keep`, that styles.css mixes into `--dt-user-bubble`. The portal
// shell overrode that token with the raw conversation fill, so the lever did
// nothing there. These rules are the whole Portal fix; a revert silently returns
// the slider to a no-op.
const REDESIGN = readFileSync(resolve(process.cwd(), 'src/components/assistant-ui/thread/redesign.css'), 'utf8')

describe('portal message bubble transparency', () => {
  it('mixes the keep lever into the portal bubble token', () => {
    const tokenRule =
      /:root\[data-shell='portal'\]\s*:is\(\[data-slot='aui_thread-content'\], \[data-room-transcript\]\)\s*\{([^}]*)\}/.exec(
        REDESIGN
      )?.[1]

    expect(tokenRule).toBeTruthy()
    expect(tokenRule).toMatch(
      /--dt-user-bubble:\s*color-mix\(\s*in srgb,\s*var\(--portal-conversation-fill\)\s*var\(--user-bubble-keep,\s*100%\),\s*transparent\s*\)/
    )
  })

  it('fades the composer bubble fill and keeps its outline at full transparency', () => {
    const bubble = /\.composer-human-message\s*\{([^}]*)\}/.exec(REDESIGN)?.[1]

    expect(bubble).toBeTruthy()
    expect(bubble).toMatch(
      /background-color:\s*color-mix\(\s*in srgb,\s*var\(--portal-conversation-fill\)\s*var\(--user-bubble-keep,\s*100%\),\s*transparent\s*\)/
    )
    expect(bubble).toMatch(
      /border-color:\s*color-mix\(\s*in srgb,\s*var\(--portal-stroke-control\)\s*calc\(100% - var\(--user-bubble-keep,\s*100%\)\),\s*transparent\s*\)/
    )
    expect(bubble).not.toMatch(/background-color:\s*var\(--portal-conversation-fill\)/)
  })
})
