import assert from 'node:assert/strict'

import { test } from 'vitest'

import { locateHermes } from './remote-lifecycle'
import { fakeSsh } from './remote-lifecycle.test-helpers'

test('locateHermes skips an invalid PATH candidate without masking transport errors', async () => {
  const ssh = fakeSsh([
    [/command -v hermes/, 'HERMES_LOGIN_PROBE:FOUND:hermes\n'],
    [/\[ -x .*\.local\/bin\/hermes/, 'OK']
  ])

  assert.equal(await locateHermes(ssh, ''), '~/.local/bin/hermes')
})

test('locateHermes reports indeterminate discovery for an invalid PATH candidate', async () => {
  const ssh = fakeSsh([[/command -v hermes/, 'HERMES_LOGIN_PROBE:FOUND:hermes\n']])

  await assert.rejects(
    () => locateHermes(ssh, ''),
    (err: any) => {
      assert.equal(err.kind, 'hermes-discovery-incomplete')
      return true
    }
  )
})

test('locateHermes treats empty probe output as indeterminate, not absent', async () => {
  const ssh = fakeSsh([[/command -v hermes/, '']])

  await assert.rejects(
    () => locateHermes(ssh, ''),
    (err: any) => {
      assert.equal(err.kind, 'hermes-discovery-incomplete')
      return true
    }
  )
})

test('locateHermes propagates transport failures instead of calling the host Hermes-less', async () => {
  const timeout = Object.assign(new Error('ssh timed out'), { kind: 'timeout' })
  const auto = fakeSsh([[/command -v hermes/, timeout]])

  await assert.rejects(
    () => locateHermes(auto, ''),
    (err: any) => {
      assert.equal(err.kind, 'timeout')

      return true
    }
  )

  const explicit = fakeSsh([[/\[ -x .*\/opt\/hermes/, timeout]])

  await assert.rejects(
    () => locateHermes(explicit, '/opt/hermes'),
    (err: any) => {
      assert.equal(err.kind, 'timeout')

      return true
    }
  )
})
