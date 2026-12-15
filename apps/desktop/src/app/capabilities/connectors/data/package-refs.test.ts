import { describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { connectorTitle } from '@/lib/connector-tools'

import { uninstallConfirmBody } from '../../plugins/plugin-uninstall'
import { en as enConnectionsCopy } from '../redesign/connections-copy'

import { joinImpactNames, packagesUsingApp } from './package-refs'

// Two packages on this agent refer to one Gmail account: one declares it, one only names its tools.
const rows = [
  { connectors: [{ basis: 'mentioned' as const, slug: 'gmail' }], name: 'triage' },
  { connectors: [{ basis: 'declared' as const, slug: 'gmail' }], name: 'mail-digest' },
  { connectors: [{ basis: 'declared' as const, slug: 'notion' }], name: 'notes' },
  { name: 'snap' }
]

describe('disconnect and uninstall impact', () => {
  it('names both packages that use the app on disconnect, the inferred one marked uncertain', () => {
    const users = packagesUsingApp(rows, 'gmail')

    expect(users).toEqual([
      { name: 'mail-digest', uncertain: false },
      { name: 'triage', uncertain: true }
    ])
    expect(enConnectionsCopy.disconnect.usedBy(joinImpactNames(users, enConnectionsCopy.disconnect.mayUse))).toBe(
      'Plugins on this agent that use it: mail-digest, triage (may use).'
    )
  })

  it('names only the rows it is given: another agent\u2019s packages never reach the disconnect copy', () => {
    expect(packagesUsingApp(rows.slice(2), 'gmail')).toEqual([])
  })

  it('says uninstalling one of them keeps the app connected for the other', () => {
    const body = uninstallConfirmBody(rows[1], 'Work', en.skills.plugins)

    expect(body).toContain(en.skills.plugins.uninstallConfirmBody('mail-digest', 'Work'))
    expect(body).toContain(`Connected apps it uses stay connected: ${connectorTitle('gmail')}.`)
    expect(body).toContain('other plugins and agents keep using it')
  })

  it('leaves the uninstall copy as it was for a package that refers to no app', () => {
    expect(uninstallConfirmBody(rows[3], 'Work', en.skills.plugins)).toBe(
      en.skills.plugins.uninstallConfirmBody('snap', 'Work')
    )
  })
})
