import assert from 'node:assert/strict'

import { test } from 'vitest'

import { connect, scrapeReadyPort, spawnLogPath } from './remote-lifecycle'

const OWNERSHIP_ID = '0123456789abcdef0123456789abcdef'
const SPAWN_NONCE = '0123456789abcdef'
const MISSING_PROFILE_LOG = "Error: Profile 'operator' does not exist. Create it with: hermes profile create operator\n"

function logSsh(log: string) {
  return {
    async exec(cmd: string) {
      return cmd.startsWith('cat ') ? log : ''
    }
  }
}

test('scrapeReadyPort explains a missing remote profile', async () => {
  await assert.rejects(
    () => scrapeReadyPort(logSsh(MISSING_PROFILE_LOG), spawnLogPath(OWNERSHIP_ID, SPAWN_NONCE), { timeoutMs: 1000 }),
    (err: any) => {
      assert.equal(err.kind, 'remote-profile-missing')
      assert.equal(err.profile, 'operator')
      assert.match(err.message, /remote Hermes profile 'operator' does not exist/)
      assert.match(err.message, /hermes profile create operator/)

      return true
    }
  )
})

test('scrapeReadyPort keeps the port of a serve that announced it before a profile error line', async () => {
  const log = `HERMES_DASHBOARD_READY port=43123\nFileNotFoundError: Profile 'ghost' does not exist.\n`

  assert.equal(await scrapeReadyPort(logSsh(log), spawnLogPath(OWNERSHIP_ID, SPAWN_NONCE), { timeoutMs: 1000 }), 43123)
})

test('connect() reports a missing remote profile instead of waiting out the ready timeout', async () => {
  // A remote whose serve printed its startup error and exited: the spawn pid is
  // gone and the log never gets a READY line.
  const ssh = {
    async exec(cmd: string) {
      if (/setsid|nohup/.test(cmd)) {
        return '777\n'
      }

      if (cmd.includes('.hermes-update-in-progress')) {
        return 'CLEAR'
      }

      if (cmd.includes('[ -x')) {
        return 'OK'
      }

      if (cmd.includes('grep -q ssh-session-token-file')) {
        return 'YES\n'
      }

      if (cmd.includes('kill -0')) {
        return 'DEAD'
      }

      return /^cat .*\.log/.test(cmd) ? MISSING_PROFILE_LOG : ''
    }
  }

  await assert.rejects(
    () =>
      connect({
        ssh,
        ownershipId: OWNERSHIP_ID,
        profile: 'operator',
        platform: { os: 'Linux', arch: 'x86_64' },
        forward: async () => {},
        pickLocalPort: async () => 50001,
        waitForHermes: async () => {},
        probeReuseProof: async () => 'authenticated-ok',
        adoptServedToken: async (_baseUrl, token) => token,
        readyTimeoutMs: 5000
      }),
    (err: any) => {
      assert.equal(err.kind, 'remote-profile-missing')
      assert.equal(err.profile, 'operator')

      return true
    }
  )
})
