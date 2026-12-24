import { describe, expect, it } from 'vitest'

import { prefixDuplicateProjectNamesWithParentFolders } from './workspace-controls'

const e = (id: string, cwd: string) => ({ cwd, id, label: cwd.split(/[\\/]/).pop() ?? '' })

describe('prefixDuplicateProjectNamesWithParentFolders', () => {
  it('leaves unique names alone', () => {
    expect(prefixDuplicateProjectNamesWithParentFolders([e('a', 'D:/Work/alpha'), e('b', 'D:/Work/beta')]).size).toBe(0)
  })

  it('adds one parent when that is enough', () => {
    const out = prefixDuplicateProjectNamesWithParentFolders([
      e('a', String.raw`C:\Users\me\Downloads\app`),
      e('b', String.raw`D:\Work\app`)
    ])

    expect(out.get('a')).toBe('Downloads/app')
    expect(out.get('b')).toBe('Work/app')
  })

  it('collapses the middle when more than one parent is needed', () => {
    const out = prefixDuplicateProjectNamesWithParentFolders([e('a', 'D:/A/x/Project'), e('b', 'D:/B/x/Project')])

    expect(out.get('a')).toBe('A/.../Project')
    expect(out.get('b')).toBe('B/.../Project')
  })
})
