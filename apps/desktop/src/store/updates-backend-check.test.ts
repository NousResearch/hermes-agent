import { describe, expect, it } from 'vitest'

import { deriveUpdateStatus } from '@/components/update-status'
import { en } from '@/i18n/en'
import type { BackendUpdateCheckResponse } from '@/types/hermes'

import { mapBackendCheck } from './updates-backend-check'

const response = (over: Partial<BackendUpdateCheckResponse> = {}): BackendUpdateCheckResponse => ({
  install_method: 'git',
  current_version: '9.9.9',
  behind: 0,
  update_available: false,
  can_apply: true,
  update_command: null,
  message: null,
  ...over
})

describe('mapBackendCheck', () => {
  it('surfaces a failed check instead of claiming the backend is up to date', () => {
    // The endpoint answers `behind: null` + a message when it could not run the check
    // (GitHub unreachable, rate limited, offline). Folding that to 0 reported "you're on
    // the latest version" for a check that never happened.
    const status = mapBackendCheck(
      response({ behind: null, message: "Couldn't reach the update source — try again later." })
    )

    expect(status.error).toBe('check-failed')
    expect(status.updateAvailable).not.toBe(true)
    expect(status.message).toContain("Couldn't reach the update source")
    expect(status.targetSha).toBeUndefined()
  })

  it('carries the configured repository and branch, and nothing when none is set', () => {
    const status = mapBackendCheck(
      response({
        behind: 3,
        branch: 'dev-test',
        repository: 'someone/fork',
        source: 'someone/fork@dev-test',
        update_available: true
      })
    )

    expect(status).toMatchObject({ behind: 3, repository: 'someone/fork', source: 'someone/fork@dev-test' })
    expect(mapBackendCheck(response()).source).toBeUndefined()
  })

  it('still reports an up-to-date backend when the check ran and found no gap', () => {
    const status = mapBackendCheck(response({ behind: 0, message: "You're on the latest version." }))

    expect(status.error).toBeUndefined()
    expect(status.behind).toBe(0)
    expect(status.updateAvailable).not.toBe(true)
  })

  it('preserves track metadata when up to date across stable, ahead-of-release, main, canary, and older backends', () => {
    const stable = mapBackendCheck(
      response({
        channel: 'stable',
        branch: null,
        source_version: '0.23.6',
        ahead_of_release: false
      })
    )

    expect(stable.channel).toBe('stable')
    expect(stable.branch).toBeUndefined()
    expect(stable.sourceVersion).toBe('0.23.6')
    expect(stable.aheadOfRelease).toBe(false)
    expect(stable.latestTag).toBeUndefined()

    const ahead = mapBackendCheck(
      response({
        channel: 'stable',
        branch: null,
        source_version: '0.23.6',
        ahead_of_release: true
      })
    )

    expect(ahead.channel).toBe('stable')
    expect(ahead.sourceVersion).toBe('0.23.6')
    expect(ahead.aheadOfRelease).toBe(true)

    const main = mapBackendCheck(
      response({
        channel: null,
        branch: 'main',
        source_version: null,
        ahead_of_release: null
      })
    )

    expect(main.channel).toBeUndefined()
    expect(main.branch).toBe('main')
    expect(main.sourceVersion).toBeUndefined()
    expect(main.aheadOfRelease).toBeUndefined()

    const canary = mapBackendCheck(
      response({
        channel: 'canary',
        branch: null,
        source_version: '0.24.0',
        ahead_of_release: false
      })
    )

    expect(canary.channel).toBe('canary')
    expect(canary.sourceVersion).toBe('0.24.0')
    expect(canary.aheadOfRelease).toBe(false)

    const legacy = mapBackendCheck(response())

    expect(legacy.channel).toBeUndefined()
    expect(legacy.branch).toBeUndefined()
    expect(legacy.sourceVersion).toBeUndefined()
    expect(legacy.aheadOfRelease).toBeUndefined()
    expect(legacy.channelSelectable).toBeUndefined()

    const selectable = mapBackendCheck(response({ channel: 'canary', channel_selectable: true }))
    expect(selectable.channelSelectable).toBe(true)

    const notSelectable = mapBackendCheck(response({ channel: 'canary', channel_selectable: false }))
    expect(notSelectable.channelSelectable).toBeUndefined()
  })

  it('names a held backend instead of calling it the latest version', () => {
    const status = mapBackendCheck(response({ held: 'downgrade', source_version: '0.22.2' }))

    const view = deriveUpdateStatus({
      apply: { applying: false, stage: 'idle', message: '', percent: null, error: null, command: null, log: [] },
      checking: false,
      held: en.settings.about.channel.heldBody,
      status,
      target: 'backend',
      u: en.updates
    })

    expect(view.updateAvailable).toBe(false)
    expect(view.line).toBe(en.settings.about.channel.heldBody('v0.22.2'))
  })

  it('keeps a real gap intact', () => {
    const status = mapBackendCheck(response({ behind: 3, update_available: true }))

    expect(status.error).toBeUndefined()
    expect(status.behind).toBe(3)
    expect(status.updateAvailable).toBe(true)
    expect(status.targetSha).toBe('backend:9.9.9')
  })

  it('maps the "behind but uncountable" sentinel to behind: null, not 0', () => {
    // The producer answers behind: -1 (source_check.UPDATE_AVAILABLE_NO_COUNT)
    // when the checkout is behind but the count can't be computed (shallow
    // clone without a merge-base, unusable compare API). DesktopUpdateStatus
    // types that state as null — "never render it as a literal number" — so
    // clamping -1 to 0 made it byte-identical to the up-to-date answer while
    // updateAvailable still pitched the install.
    const status = mapBackendCheck(response({ behind: -1, update_available: true }))

    expect(status.error).toBeUndefined()
    expect(status.behind).toBeNull()
    expect(status.updateAvailable).toBe(true)
    expect(status.targetSha).toBe('backend:9.9.9')
  })

  it('leaves a backend that cannot self-update to the unsupported branch', () => {
    // pip/nix and managed runtimes also answer `behind: null`, but `can_apply: false` renders
    // the "not available" copy first — those must not be turned into failures.
    const status = mapBackendCheck(response({ can_apply: false, behind: null, message: 'pip install -U hermes-agent' }))

    expect(status.supported).toBe(false)
    expect(status.error).toBeUndefined()
    expect(status.message).toBe('pip install -U hermes-agent')
  })
})
