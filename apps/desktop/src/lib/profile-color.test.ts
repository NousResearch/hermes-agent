import { describe, expect, it } from 'vitest'

import { profileColor, resolveProfileColor } from './profile-color'

describe('resolveProfileColor', () => {
  it('ignores inherited Object.prototype properties when looking up overrides', () => {
    for (const name of ['constructor', 'toString', 'valueOf', 'hasOwnProperty', '__proto__']) {
      expect(resolveProfileColor(name, {})).toBe(profileColor(name))
    }
  })

  it('still honors own overrides', () => {
    expect(resolveProfileColor('constructor', { constructor: '#ff33aa' })).toBe('#ff33aa')
    expect(resolveProfileColor('research', Object.fromEntries([['research', '#00f279']]))).toBe('#00f279')
  })
})
