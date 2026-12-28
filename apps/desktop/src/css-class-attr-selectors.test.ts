import { describe, expect, it } from 'vitest'

import { rewriteNotProseSelector } from '../scripts/rewrite-not-prose'

describe('rewriteNotProseSelector', () => {
  it('rewrites Tailwind Typography [class~=not-prose] in emitted CSS assets only', () => {
    const plugin = rewriteNotProseSelector()
    const bundle: Record<string, { fileName: string; source?: string | Uint8Array; type: string }> = {
      'assets/main.css': {
        fileName: 'assets/main.css',
        source:
          '.prose :not(:where([class~=not-prose],[class~=not-prose] *)),[class~="not-prose"],[class~=\'not-prose\']{color:red}',
        type: 'asset'
      },
      'assets/main.js': {
        fileName: 'assets/main.js',
        source: 'const keep = "[class~=not-prose]"',
        type: 'asset'
      }
    }

    plugin.generateBundle({}, bundle)
    expect(bundle['assets/main.css']!.source).toBe(
      '.prose :not(:where(.not-prose,.not-prose *)),.not-prose,.not-prose{color:red}'
    )
    expect(bundle['assets/main.js']!.source).toBe('const keep = "[class~=not-prose]"')
  })
})
