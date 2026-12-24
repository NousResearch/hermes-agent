import fs from 'node:fs'
import path from 'node:path'

import { expect, test } from 'vitest'

const desktopRoot = path.resolve(import.meta.dirname, '..')
const read = (rel) => fs.readFileSync(path.join(desktopRoot, rel), 'utf8')

// Guard against static re-imports pulling these on-demand modules back into eager boot.
const LAZY_BOUNDARIES = [
  {
    file: 'src/components/chat/code-editor.tsx',
    forbidden: [/^\s*import\s+(?!type\b)[\s\S]*?from\s+['"]@codemirror\//m],
    reason: 'CodeEditor lazy-loads CodeMirror 6 on first edit mount'
  },
  {
    file: 'src/app/redesign/design-system/palette.ts',
    forbidden: [/^\s*import\s+(?!type\b)[\s\S]*?from\s+['"]\.\/design-system-copy['"]/m],
    reason: '⌘K Design system row reads design-system-title instead of the full copy catalog'
  },
  {
    file: 'src/app/chat/preview-tile.tsx',
    forbidden: [/^\s*import\s+(?!type\b)[\s\S]*?from\s+['"]\.\/right-rail\/preview['"]/m],
    reason: 'PreviewTilePane stays lazy until a preview tab mounts'
  },
  {
    file: 'src/app/contrib/controller.tsx',
    forbidden: [/^\s*import\s+(?!type\b)[\s\S]*?from\s+['"]\.\.\/chat\/browser-popout-shell['"]/m],
    reason: 'BrowserPopoutShell stays lazy until ?win=browser mounts'
  },
  {
    file: 'src/app/agent-settings/agent-settings.css',
    forbidden: [/@import\s+['"][^'"]*connections\.css['"]/],
    reason: 'connections.css is imported from JS so Vite emits one shared CSS chunk'
  },
  {
    file: 'src/app/messaging/messaging.css',
    forbidden: [/@import\s+['"][^'"]*connections\.css['"]/],
    reason: 'connections.css is imported from JS so Vite emits one shared CSS chunk'
  }
]

for (const { file, forbidden, reason } of LAZY_BOUNDARIES) {
  test(`${file} keeps heavy dependency off eager boot (${reason})`, () => {
    const src = read(file)
    for (const pattern of forbidden) {
      expect(src, `${file} matched ${pattern}`).not.toMatch(pattern)
    }
  })
}
