// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { machineVersionCopy } from '@/app/settings/machine-version-copy'
import { mapBackendCheck } from '@/store/updates-backend-check'

import { namedMachineUpdate } from './updates-overlay-idle'

const copy = machineVersionCopy('en')

const status = mapBackendCheck({
  behind: -1,
  can_apply: true,
  current_version: '1.0.2',
  install_method: 'git',
  message: null,
  source_version: '1.0.3',
  update_available: true,
  update_command: 'hermes update'
})

describe('the updates window names the machine a backend update is for', () => {
  it('names the machine and both ends of the move', () => {
    expect(namedMachineUpdate('Cloud box', status, copy)).toEqual({
      body: 'Currently on v1.0.2. Updating installs v1.0.3.',
      title: 'Cloud box: update available'
    })
  })

  it('keeps the generic copy for a window with no saved machine, and the generic body without a target', () => {
    expect(namedMachineUpdate(null, status, copy)).toBeNull()
    expect(namedMachineUpdate('Cloud box', { ...status, latestTag: undefined }, copy)).toEqual({
      title: 'Cloud box: update available'
    })
  })
})
