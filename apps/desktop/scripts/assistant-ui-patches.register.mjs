// `node --import` hook: Vitest loads node_modules through Node, past the Vite plugin. Patch the
// same files here, so tests run the code the app ships without inlining the whole package family.
import { registerHooks } from 'node:module'

import { applyAssistantUiPatches, patchedFileOf } from './assistant-ui-patches.mjs'

registerHooks({
  load(url, context, nextLoad) {
    const loaded = nextLoad(url, context)
    const name = patchedFileOf(url)

    return name ? { ...loaded, source: applyAssistantUiPatches(name, new TextDecoder().decode(loaded.source)) } : loaded
  }
})
