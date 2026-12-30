import { describe, expect, it } from 'vitest'

import type { PluginRecord } from '@/contrib/plugins-store'
import type { AgentPluginRow } from '@/store/agent-plugins'

import { desktopHalfIdentifier, desktopHalfPlan, mergePluginPackages } from './plugin-packages'

const agent = (over: Partial<AgentPluginRow>): AgentPluginRow => ({
  description: '',
  key: over.name ?? 'x',
  name: 'x',
  source: 'git',
  status: 'enabled',
  version: '1.0.0',
  ...over
})

const desktop = (over: Partial<PluginRecord>): PluginRecord => ({
  id: 'x',
  kind: 'disk',
  name: 'x',
  status: 'loaded',
  ...over
})

describe('mergePluginPackages', () => {
  it('shows a unified package as ONE row with both halves, never two rows', () => {
    const rows = mergePluginPackages(
      [desktop({ id: 'media', name: 'Media Studio', packageName: 'hermes-media-studio' })],
      [agent({ name: 'hermes-media-studio', has_desktop_half: true, description: 'Generate media.' })]
    )

    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({ kind: 'both', agentMissingInProfile: false, desktopMissing: false })
    expect(rows[0].desktop?.id).toBe('media')
    expect(rows[0].agent?.name).toBe('hermes-media-studio')
  })

  it('pairs a desktop half with an agent row whose folder differs from its manifest name', () => {
    // Electron names the half after the package FOLDER (plugins/<folder>/desktop);
    // the agent row is named from its manifest. `hermes plugins install` lands a
    // package at plugins/<manifest name>, but a self-cloned one (the README's
    // `git clone … ~/.hermes/plugins/hermes-subscription-meter`) keeps the repo
    // name. The join key has to be the folder or it splits into two rows.
    const rows = mergePluginPackages(
      [desktop({ id: 'meter-ui', name: 'Meter', packageName: 'hermes-subscription-meter' })],
      [
        agent({
          name: 'subscription-meter',
          has_desktop_half: true,
          install_dir: '/home/u/.hermes/plugins/hermes-subscription-meter'
        })
      ]
    )

    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({ kind: 'both', agentMissingInProfile: false, desktopMissing: false })
    expect(rows[0].agent?.name).toBe('subscription-meter')
  })

  it('a desktop half whose agent half is absent from THIS profile offers the install-here affordance', () => {
    const rows = mergePluginPackages([desktop({ id: 'media', packageName: 'hermes-media-studio' })], [])

    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({ kind: 'both', agent: null, agentMissingInProfile: true })
  })

  it('an agent package that declares a desktop half not yet copied to the app is flagged pending', () => {
    const rows = mergePluginPackages([], [agent({ name: 'pkg', has_desktop_half: true })])

    expect(rows[0]).toMatchObject({ kind: 'both', desktop: null, desktopMissing: true })
  })

  it('keeps an unmarked app-root copy its own row rather than guessing from the folder name', () => {
    const rows = mergePluginPackages(
      [
        desktop({
          id: 'hermes-talk',
          name: 'Hermes Talk',
          file: '/Users/me/.hermes/desktop-plugins/hermes-talk/plugin.js'
        })
      ],
      [agent({ name: 'hermes-talk', has_desktop_half: true })]
    )

    expect(rows.map(row => [row.key, row.kind])).toEqual([
      ['hermes-talk', 'both'],
      ['desktop:hermes-talk', 'desktop']
    ])
  })

  it('leaves a same-named standalone desktop plugin alone when the agent package has no desktop half', () => {
    const rows = mergePluginPackages(
      [desktop({ id: 'clock', name: 'Clock', file: '/Users/me/.hermes/desktop-plugins/clock/plugin.js' })],
      [agent({ name: 'clock' })]
    )

    expect(rows.map(row => [row.key, row.kind])).toEqual([
      ['clock', 'agent'],
      ['desktop:clock', 'desktop']
    ])
  })

  it('standalone desktop plugins and agent-only packages keep one empty side; unified rows sort first', () => {
    const rows = mergePluginPackages(
      [desktop({ id: 'bots', name: 'Bots', kind: 'bundled' }), desktop({ id: 'u', packageName: 'unified' })],
      [agent({ name: 'snapcompact' }), agent({ name: 'unified', has_desktop_half: true })]
    )

    expect(rows.map(r => [r.key, r.kind])).toEqual([
      ['unified', 'both'],
      ['snapcompact', 'agent'],
      ['desktop:bots', 'desktop']
    ])
  })
})

describe('desktopHalfIdentifier', () => {
  it('resolves owner/repo and a GitHub subdir to an identifier the installer reads back', () => {
    expect(desktopHalfIdentifier('acme/toolkit')).toBe('https://github.com/acme/toolkit.git')
    expect(desktopHalfIdentifier('acme/toolkit', 'catalog')).toBe('https://github.com/acme/toolkit/tree/HEAD/catalog')
    expect(desktopHalfIdentifier('https://github.com/acme/toolkit.git', 'catalog')).toBe(
      'https://github.com/acme/toolkit/tree/HEAD/catalog'
    )
  })

  it('keeps a non-GitHub URL as-is and appends a subdir with #', () => {
    expect(desktopHalfIdentifier('https://git.example.com/acme/toolkit.git')).toBe(
      'https://git.example.com/acme/toolkit.git'
    )
    expect(desktopHalfIdentifier('https://git.example.com/acme/toolkit.git', 'pkg')).toBe(
      'https://git.example.com/acme/toolkit.git#pkg'
    )
  })
})

describe('desktopHalfPlan', () => {
  const SHA = 'a'.repeat(40)

  it('plans a missing half from the backend row source and exact revision', () => {
    const [pkg] = mergePluginPackages(
      [],
      [
        agent({
          has_desktop_half: true,
          installed_source: 'https://github.com/acme/toolkit.git#catalog',
          installed_sha: SHA,
          name: 'toolkit'
        })
      ]
    )

    expect(desktopHalfPlan(pkg)).toEqual({
      identifier: 'https://github.com/acme/toolkit/tree/HEAD/catalog',
      key: 'toolkit',
      name: 'toolkit',
      sha: SHA,
      state: 'missing'
    })
  })

  it('plans a reinstall when the local copy records a different commit', () => {
    const [pkg] = mergePluginPackages(
      [
        desktop({
          id: 'toolkit',
          name: 'Toolkit',
          packageName: 'toolkit',
          packageOrigin: { repo: 'https://github.com/acme/toolkit.git', sha: 'b'.repeat(40) }
        })
      ],
      [
        agent({
          has_desktop_half: true,
          installed_source: 'https://github.com/acme/toolkit.git',
          installed_sha: SHA,
          name: 'toolkit'
        })
      ]
    )

    expect(desktopHalfPlan(pkg)).toMatchObject({ sha: SHA, state: 'stale' })
  })

  it('does not infer a backend source from an app-only record or accept an incomplete revision', () => {
    const local = desktop({
      id: 'toolkit',
      packageName: 'toolkit',
      packageOrigin: { repo: 'https://github.com/acme/toolkit.git', sha: 'b'.repeat(40) }
    })
    const [noSource] = mergePluginPackages(
      [local],
      [agent({ has_desktop_half: true, installed_sha: SHA, name: 'toolkit' })]
    )
    const [shortSha] = mergePluginPackages(
      [],
      [
        agent({
          has_desktop_half: true,
          installed_source: 'https://github.com/acme/toolkit.git',
          installed_sha: 'abc',
          name: 'toolkit'
        })
      ]
    )
    const [sameSha] = mergePluginPackages(
      [{ ...local, packageOrigin: { repo: 'https://github.com/acme/toolkit.git', sha: SHA.toUpperCase() } }],
      [
        agent({
          has_desktop_half: true,
          installed_source: 'https://github.com/acme/toolkit.git',
          installed_sha: SHA,
          name: 'toolkit'
        })
      ]
    )
    expect(desktopHalfPlan(noSource)).toBeNull()
    expect(desktopHalfPlan(shortSha)).toBeNull()
    expect(desktopHalfPlan(sameSha)).toBeNull()
  })

  it('leaves a current copy, a hand-copied half, and a row with no source alone', () => {
    const [current] = mergePluginPackages(
      [
        desktop({
          id: 'toolkit',
          packageName: 'toolkit',
          packageOrigin: { repo: 'acme/toolkit', sha: SHA }
        })
      ],
      [
        agent({
          has_desktop_half: true,
          installed_source: 'https://github.com/acme/toolkit.git',
          installed_sha: SHA,
          name: 'toolkit'
        })
      ]
    )

    const [handCopied] = mergePluginPackages(
      [desktop({ id: 'toolkit', packageName: 'toolkit' })],
      [
        agent({
          has_desktop_half: true,
          installed_source: 'https://github.com/acme/toolkit.git',
          installed_sha: SHA,
          name: 'toolkit'
        })
      ]
    )

    const [noSource] = mergePluginPackages([], [agent({ has_desktop_half: true, installed_sha: SHA, name: 'toolkit' })])

    expect(desktopHalfPlan(current)).toBeNull()
    expect(desktopHalfPlan(handCopied)).toBeNull()
    expect(desktopHalfPlan(noSource)).toBeNull()
  })
})
