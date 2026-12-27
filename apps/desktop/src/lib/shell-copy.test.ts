import { atom } from 'nanostores'
import { afterEach, expect, it } from 'vitest'

import { providePortalPresentation } from '@/store/shell-presentation'

import { shellCopy } from './shell-copy'

const portal = atom(false)

afterEach(() => {
  portal.set(false)
  providePortalPresentation(atom(false))
})

it('picks the wording of the shell on screen, re-read per message', () => {
  const copy = () => shellCopy({ classic: 'Gateway', redesign: 'Machine' })
  providePortalPresentation(portal)

  expect(copy()).toBe('Gateway')
  portal.set(true)
  expect(copy()).toBe('Machine')
  portal.set(false)
  expect(copy()).toBe('Gateway')
})
