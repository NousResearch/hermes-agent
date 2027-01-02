import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  extractReleaseHighlights,
  fetchUpdateNotes,
  latestMergedPrTitles,
  updateNotesSource,
  updateNotesUrl,
  updateReleaseTag
} from './update-notes'

const jsonResponse = (body: unknown, status = 200): Response => new Response(JSON.stringify(body), { status })

const fetchItems = async (...args: Parameters<typeof fetchUpdateNotes>): Promise<string[]> =>
  (await fetchUpdateNotes(...args)).items

let fakeNow = Date.now()

function advanceClock(ms = 11 * 60_000): number {
  fakeNow += ms
  vi.spyOn(Date, 'now').mockReturnValue(fakeNow)

  return fakeNow
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('update notes', () => {
  it('summarizes a release as its highlight headlines, and falls back to the first bullet list', () => {
    const major = [
      '# Hermes Agent v0.22.0',
      '> The Threshold Release.',
      '## ✨ Highlights',
      '- **A first launch that sets itself up** — Open the desktop app ([#1](https://x/pull/1) — @a)',
      '- **Connectors: Hermes works inside your apps** — The agent can now act.',
      '- Plain [linked](https://x) bullet with `code` ([#2](https://x/pull/2))',
      '## ⚠️ Upgrade notes',
      '- **Python 3.14 is the runtime** for managed installs.'
    ].join('\n')

    const patch = [
      '**What this patch ships:**',
      '- **Updates now follow tagged releases.** A source install updates to releases.',
      '- **Reasoning survives resume.** Signed thinking replays.',
      '## Updating',
      '- Desktop app: updates itself.'
    ].join('\n')

    expect(extractReleaseHighlights(major)).toEqual([
      'A first launch that sets itself up',
      'Connectors: Hermes works inside your apps',
      'Plain linked bullet with code'
    ])
    expect(extractReleaseHighlights(patch)).toEqual(['Updates now follow tagged releases', 'Reasoning survives resume'])
    expect(
      extractReleaseHighlights(
        '## Updating\r\n- Docker: pull :stable\r\n## Security Fixes\r\n**Auth**\r\n- Spoofed headers reset limits (#1)'
      )
    ).toEqual(['Spoofed headers reset limits'])
    // The dialog clamps the display; the item keeps its whole text for hover.
    expect(extractReleaseHighlights(`## Highlights\n- **${'word '.repeat(60).trim()}**`)[0]).toHaveLength(299)
  })

  it('lists the newest merged PRs, pinned to the update when its commit list is complete', () => {
    const pulls = [
      { title: 'closed unmerged', merged_at: null, merge_commit_sha: 'aaaaaaa1' },
      { title: 'older', merged_at: '2026-10-14T01:00:00Z', merge_commit_sha: 'bbbbbbb1' },
      { title: 'newest', merged_at: '2026-10-14T03:00:00Z', merge_commit_sha: 'ccccccc1' },
      { title: 'installed already', merged_at: '2026-10-13T00:00:00Z', merge_commit_sha: 'ddddddd1' }
    ]

    expect(latestMergedPrTitles(pulls, [], null)).toEqual(['newest', 'older', 'installed already'])
    // Backend rows carry 7-char SHAs; the update holds only these two commits.
    expect(latestMergedPrTitles(pulls, [{ sha: 'ccccccc' }, { sha: 'bbbbbbb' }], 2)).toEqual(['newest', 'older'])
    // An incomplete list (more behind than listed) cannot exclude anything.
    expect(latestMergedPrTitles(pulls, [{ sha: 'ccccccc' }], 300)).toHaveLength(3)

    expect(updateNotesSource({ channel: 'stable', sourceVersion: '0.22.0' })).toEqual({
      kind: 'release',
      tag: 'v0.22.0'
    })
    expect(updateNotesSource({ branch: 'main' })).toEqual({ kind: 'prs' })
    expect(updateNotesSource({ branch: 'my-feature' })).toBeNull()
    expect(updateNotesSource({ branch: 'my-feature', channel: 'main' })).toBeNull()
    expect(updateNotesSource({ channel: 'main' })).toEqual({ kind: 'prs' })
    expect(updateNotesSource({ channel: 'stable', rollback: true, sourceVersion: '0.21.0' })).toBeNull()
  })

  it('keeps bold category labels and strips trailing PR refs, commit SHAs, and authors', () => {
    const body = [
      '## Highlights',
      '- **Desktop:** Hermes tells you when a restart is needed ([#167519](https://x/pull/167519)).',
      '- **Desktop**: Shows release notes for packaged installs ([#167520](https://x/pull/167520)).',
      '- Fix startup race on Windows ([87505945](https://x/commit/87505945)) — @user'
    ].join('\n')

    expect(extractReleaseHighlights(body)).toEqual([
      'Desktop: Hermes tells you when a restart is needed',
      'Desktop: Shows release notes for packaged installs',
      'Fix startup race on Windows'
    ])
  })

  it('extracts prose paragraphs from v1.0.7-shaped prose-only release bodies', () => {
    const body = [
      '# Hermes Agent v1.0.7',
      '',
      '**Release Date:** December 18, 2026',
      '',
      '> Intro tagline for the release.',
      '',
      '<!-- HERMES_BUILDS_TABLE -->',
      '| Platform | Download |',
      '| --- | --- |',
      '| Windows | [MSIX](https://x/msix) |',
      '<!-- /HERMES_BUILDS_TABLE -->',
      '',
      '## About this release',
      '',
      'First paragraph explains the main change',
      'wrapped across two lines.',
      '',
      'Second paragraph includes a [link](https://x/docs) and **emphasis**.',
      '',
      'Third paragraph wraps up the release summary.',
      '',
      '## Updating',
      '',
      '- Desktop app updates itself.',
      '- Source installs run `hermes update`.',
      '',
      '**Full Changelog:** https://x/compare/v1.0.6...v1.0.7',
      '',
      '> [!NOTE]',
      '> Auto-waived smoke test passed after retry.'
    ].join('\n')

    expect(extractReleaseHighlights(body)).toEqual([
      'First paragraph explains the main change wrapped across two lines',
      'Second paragraph includes a link and emphasis',
      'Third paragraph wraps up the release summary'
    ])
  })

  it('handles unclosed build-table comments, updating headings, blockquotes, and empty bodies', () => {
    const unclosedAndUpdating = [
      '<!-- HERMES_BUILDS_TABLE -->',
      '| OS | File |',
      '| --- | --- |',
      '| macOS | hermes.dmg |',
      '',
      '## Windows app on v1.0.0-v1.0.2: updating to this release',
      'Reinstall the MSIX package once to pick up the new feed.',
      '',
      '## About this release',
      '```bash',
      '# comment inside fence',
      'echo ignored',
      '```',
      '---',
      '![banner](https://x/banner.png)',
      'Fixes updater notes across desktop channels.',
      '',
      '**Full Changelog:** https://x/compare/v1.0.4...v1.0.5',
      '',
      '## Smoke tests',
      'All automated smoke checks passed.',
      '',
      '## Downloads',
      'Grab the installer from the release assets.'
    ].join('\n')

    expect(extractReleaseHighlights(unclosedAndUpdating)).toEqual(['Fixes updater notes across desktop channels'])
    expect(extractReleaseHighlights('# v1.0.0\n\n> A focused maintenance release.\n')).toEqual([
      'A focused maintenance release'
    ])
    expect(extractReleaseHighlights('')).toEqual([])
    expect(extractReleaseHighlights('## Updating\n- Run `hermes update`.\n')).toEqual([])
    expect(extractReleaseHighlights('> [!NOTE]\n> Automated validation only.\n')).toEqual([])
  })

  it('collects up to five bullets across multiple non-skipped canary sections', () => {
    const canary = [
      '## Features',
      '- Feature one ([11111111](https://x/commit/11111111)) — @alice',
      '## Improvements',
      '- Improvement one',
      '- Improvement two',
      '## Bug Fixes',
      '- Fix one',
      '- Fix two',
      '- Fix three'
    ].join('\n')

    expect(extractReleaseHighlights(canary)).toEqual([
      'Feature one',
      'Improvement one',
      'Improvement two',
      'Fix one',
      'Fix two'
    ])
    expect(extractReleaseHighlights('## Highlights\n- Only highlight\n## Features\n- After highlights')).toEqual([
      'Only highlight'
    ])
  })

  it('resolves release tags, notes sources, and URLs across packaged and canary channels', () => {
    const base = 'https://github.com/NousResearch/hermes-agent'

    const storeWithTag = { channel: 'stable', releaseTag: 'v1.0.7' }
    expect(updateReleaseTag(storeWithTag)).toBe('v1.0.7')
    expect(updateNotesSource(storeWithTag)).toEqual({ kind: 'release', tag: 'v1.0.7' })
    expect(updateNotesUrl(updateNotesSource(storeWithTag)!, storeWithTag)).toBe(`${base}/releases/tag/v1.0.7`)

    const storeWithoutTag = { channel: 'stable' }
    expect(updateReleaseTag(storeWithoutTag)).toBeNull()
    expect(updateNotesSource(storeWithoutTag)).toEqual({ kind: 'release', tag: null })
    expect(updateNotesUrl(updateNotesSource(storeWithoutTag)!, storeWithoutTag)).toBe(`${base}/releases/latest`)

    const appInstallerWithTag = { channel: 'stable', latestTag: '2026.8429.1051.0', releaseTag: 'v1.0.7' }
    expect(updateReleaseTag(appInstallerWithTag)).toBe('v1.0.7')
    expect(updateNotesSource(appInstallerWithTag)).toEqual({ kind: 'release', tag: 'v1.0.7' })
    expect(updateNotesUrl(updateNotesSource(appInstallerWithTag)!, appInstallerWithTag)).toBe(
      `${base}/releases/tag/v1.0.7`
    )

    const appInstallerQuadOnly = { channel: 'stable', latestTag: '2026.8429.1051.0' }
    expect(updateReleaseTag(appInstallerQuadOnly)).toBe('2026.8429.1051.0')
    expect(updateNotesSource(appInstallerQuadOnly)).toEqual({ kind: 'release', tag: null })
    expect(updateNotesUrl(updateNotesSource(appInstallerQuadOnly)!, appInstallerQuadOnly)).toBe(
      `${base}/releases/latest`
    )

    const canarySemver = { channel: 'canary', latestTag: 'v1.0.6+canary.20261218T064609Z' }
    expect(updateNotesSource(canarySemver)).toEqual({ kind: 'release', tag: 'canary.20261218T064609Z-v1.0.6' })
    expect(updateNotesUrl(updateNotesSource(canarySemver)!, canarySemver)).toBe(
      `${base}/releases/tag/canary.20261218T064609Z-v1.0.6`
    )

    const canaryStaleBase = { channel: 'canary', latestTag: 'v1.0.6' }
    expect(updateNotesSource(canaryStaleBase)).toEqual({ kind: 'prs' })
    expect(updateNotesUrl(updateNotesSource(canaryStaleBase)!, canaryStaleBase)).toBe(`${base}/commits/main`)

    const canaryQuad = { channel: 'canary', latestTag: '2026.8429.1051.0' }
    expect(updateNotesSource(canaryQuad)).toEqual({ kind: 'prs' })

    expect(updateNotesSource({ branch: 'feature/notes' })).toBeNull()
    expect(
      updateNotesSource({ channel: 'canary', latestTag: 'v1.0.6+canary.20261218T064609Z', rollback: true })
    ).toBeNull()
  })

  it('fails open without extra requests on stable errors, stable 404, and non-404 canary errors', async () => {
    for (const [tag, status] of [
      ['v0.0.1-err-403', 403],
      ['v0.0.1-err-500', 500],
      ['v0.0.1-err-404', 404]
    ] as const) {
      const fetchMock = vi.fn(async () => jsonResponse({ message: 'error' }, status))
      vi.stubGlobal('fetch', fetchMock)

      await expect(fetchItems({ kind: 'release', tag }, { channel: 'stable' })).resolves.toEqual([])
      expect(fetchMock).toHaveBeenCalledTimes(1)
    }

    const stableNet = vi.fn(async () => {
      throw new TypeError('offline')
    })
    vi.stubGlobal('fetch', stableNet)
    await expect(fetchItems({ kind: 'release', tag: 'v0.0.1-err-net' }, { channel: 'stable' })).resolves.toEqual([])
    expect(stableNet).toHaveBeenCalledTimes(1)

    const canary403 = vi.fn(async () => jsonResponse({ message: 'rate limited' }, 403))
    vi.stubGlobal('fetch', canary403)
    await expect(
      fetchItems({ kind: 'release', tag: 'canary.20261218T010101Z-v1.0.0' }, { channel: 'canary' })
    ).resolves.toEqual([])
    expect(canary403).toHaveBeenCalledTimes(1)

    const canaryNet = vi.fn(async () => {
      throw new TypeError('network down')
    })
    vi.stubGlobal('fetch', canaryNet)
    await expect(
      fetchItems({ kind: 'release', tag: 'canary.20261218T020202Z-v1.0.0' }, { channel: 'canary' })
    ).resolves.toEqual([])
    expect(canaryNet).toHaveBeenCalledTimes(1)
  })

  describe('canary updates never list a merge from after their build', () => {
    // The build is from 03:03; one merge is in it, the other landed on main two hours later.
    const tag = 'canary.20261218T030303Z-v1.0.0'
    const inBuild = { title: 'fix: in the build', merged_at: '2026-12-18T02:00:00Z', merge_commit_sha: 'aaaaaaa1' }
    const afterBuild = {
      title: 'feat: after the build',
      merged_at: '2026-12-18T05:00:00Z',
      merge_commit_sha: 'bbbbbbb1'
    }
    const known = { behind: 1, commits: [{ sha: 'aaaaaaa' }] }

    const github = (body: null | string) =>
      vi.fn(async (url: string | URL | Request) =>
        String(url).includes('/pulls?')
          ? jsonResponse([afterBuild, inBuild])
          : body === null
            ? jsonResponse({ message: 'Not Found' }, 404)
            : jsonResponse({ body })
      )

    const linkOnly =
      '**Full Changelog**: [prev...next](https://github.com/NousResearch/hermes-agent/compare/prev...next)'

    it.each([
      ['untagged', { kind: 'prs' }, null, 0, false],
      ['tagged, release 404', { kind: 'release', tag }, null, 1, true],
      ['tagged, empty body', { kind: 'release', tag }, '', 1, false],
      ['tagged, link-only body', { kind: 'release', tag }, linkOnly, 1, false]
    ] as const)(
      'lists no PRs while its commit range is unknown (%s)',
      async (_case, source, body, requests, missing) => {
        for (const range of [{}, { behind: null, commits: [] }, { behind: 300, commits: [{ sha: 'aaaaaaa' }] }]) {
          advanceClock()
          const fetchMock = github(body)
          vi.stubGlobal('fetch', fetchMock)

          await expect(fetchUpdateNotes(source, { channel: 'canary', ...range })).resolves.toEqual({
            items: [],
            missing
          })
          expect(fetchMock).toHaveBeenCalledTimes(requests)
        }
      }
    )

    it.each([
      ['untagged', { kind: 'prs' }, null, false],
      ['tagged, release 404', { kind: 'release', tag }, null, true],
      ['tagged, empty body', { kind: 'release', tag }, '', false]
    ] as const)('lists only the PRs in its complete commit list (%s)', async (_case, source, body, missing) => {
      advanceClock()
      vi.stubGlobal('fetch', github(body))

      await expect(fetchUpdateNotes(source, { channel: 'canary', ...known })).resolves.toEqual({
        items: ['fix: in the build'],
        missing
      })
    })

    it('shows the notes of its published release, and main still lists the newest merges', async () => {
      advanceClock()
      vi.stubGlobal('fetch', github('## Features\n- Published canary note'))

      await expect(fetchItems({ kind: 'release', tag }, { channel: 'canary' })).resolves.toEqual([
        'Published canary note'
      ])
      await expect(fetchItems({ kind: 'prs' }, { channel: 'main', commits: [] })).resolves.toEqual([
        'feat: after the build',
        'fix: in the build'
      ])
    })
  })

  it('remembers a missing release per tag, and never reports a failed lookup as missing', async () => {
    advanceClock()
    const fetchMock = vi.fn(async (url: string | URL | Request) =>
      String(url).endsWith('/v0.0.2-gone')
        ? jsonResponse({ message: 'Not Found' }, 404)
        : String(url).endsWith('/v0.0.2-down')
          ? jsonResponse({ message: 'error' }, 500)
          : jsonResponse({ body: '## Highlights\n- Published note' })
    )
    vi.stubGlobal('fetch', fetchMock)
    const lookup = (tag: string) => fetchUpdateNotes({ kind: 'release', tag }, { channel: 'stable' })

    await expect(lookup('v0.0.2-gone')).resolves.toEqual({ items: [], missing: true })
    await expect(lookup('v0.0.2-gone')).resolves.toEqual({ items: [], missing: true })
    expect(fetchMock).toHaveBeenCalledTimes(1)

    await expect(lookup('v0.0.2-there')).resolves.toEqual({ items: ['Published note'], missing: false })
    await expect(lookup('v0.0.2-down')).resolves.toEqual({ items: [], missing: false })
  })

  it('expires cached latest release notes after the TTL', async () => {
    advanceClock()
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse({ body: '## Highlights\n- First latest note' }, 200))
      .mockResolvedValueOnce(jsonResponse({ body: '## Highlights\n- Second latest note' }, 200))
    vi.stubGlobal('fetch', fetchMock)

    await expect(fetchItems({ kind: 'release', tag: null }, { channel: 'stable' })).resolves.toEqual([
      'First latest note'
    ])
    expect(fetchMock).toHaveBeenCalledTimes(1)

    advanceClock(5 * 60_000)
    await expect(fetchItems({ kind: 'release', tag: null }, { channel: 'stable' })).resolves.toEqual([
      'First latest note'
    ])
    expect(fetchMock).toHaveBeenCalledTimes(1)

    advanceClock(5 * 60_000 + 1)
    await expect(fetchItems({ kind: 'release', tag: null }, { channel: 'stable' })).resolves.toEqual([
      'Second latest note'
    ])
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it('ignores bullets, headings, and mismatched closers inside fenced code blocks in prose releases', () => {
    const body = [
      '# Hermes Agent v1.0.8',
      '',
      'Adds safer markdown scanning for release notes.',
      '',
      '````markdown',
      '## Highlights',
      '- Fake highlight inside longer fence',
      '```',
      '- Still inside four-backtick fence',
      '````',
      '',
      '```yaml',
      'items:',
      '- example-one',
      '- example-two',
      '~~~',
      '- still-inside-backtick-fence',
      '```',
      '',
      '~~~bash',
      '# Updating',
      '- fake-tilde-bullet',
      '~~~',
      '',
      'Keeps the real summary paragraph visible.'
    ].join('\n')

    expect(extractReleaseHighlights(body)).toEqual([
      'Adds safer markdown scanning for release notes',
      'Keeps the real summary paragraph visible'
    ])
  })

  it('recognizes opening and closing fenced code blocks indented by up to three spaces', () => {
    expect(extractReleaseHighlights('## Highlights\n```sh\nhermes version\n  ```\n- Faster startup')).toEqual([
      'Faster startup'
    ])
    expect(extractReleaseHighlights('  ```yaml\n- hidden\n  ```\nReal change')).toEqual(['Real change'])
  })

  it('ignores fenced list items in multi-section bulleted releases', () => {
    const body = [
      '## Features',
      '- Real feature one',
      '```yaml',
      '- fake-yaml-item',
      '```',
      '## Updating',
      '```bash',
      '# Features',
      '```',
      '- Ignored updating bullet',
      '## Bug Fixes',
      '- Real fix one'
    ].join('\n')

    expect(extractReleaseHighlights(body)).toEqual(['Real feature one', 'Real fix one'])
  })

  it('skips colon-outside-bold Full Changelog and Release Date lines, leaving link-only notes empty', () => {
    const linkOnly = [
      '# Hermes Agent v1.0.8 (canary.20261218T050505Z-v1.0.8)',
      '',
      '**Release Date**: December 18, 2026',
      '',
      '<!-- HERMES_BUILDS_TABLE -->',
      '',
      '**Full Changelog**: [prev...next](https://github.com/NousResearch/hermes-agent/compare/prev...next)',
      ''
    ].join('\n')

    expect(extractReleaseHighlights(linkOnly)).toEqual([])
    expect(extractReleaseHighlights('**Release Date**: December 18, 2026\n\nActual release summary.\n')).toEqual([
      'Actual release summary'
    ])
  })
})

it('links a configured repository instead of the official one', () => {
  const release = { kind: 'release', tag: 'v1.2.3' } as const
  expect(updateNotesUrl(release, { repository: 'someone/fork' })).toBe(
    'https://github.com/someone/fork/releases/tag/v1.2.3'
  )
  expect(updateNotesUrl({ kind: 'prs' }, { repository: 'someone/fork' })).toBe(
    'https://github.com/someone/fork/commits/main'
  )
  expect(updateNotesUrl(release, {})).toBe('https://github.com/NousResearch/hermes-agent/releases/tag/v1.2.3')
})

it('reads and caches release notes from the configured repository', async () => {
  advanceClock()
  const fetchMock = vi.fn(async (url: string | URL | Request) =>
    jsonResponse({ body: `## Highlights\n- ${String(url).includes('someone/fork') ? 'Fork' : 'Official'} notes` })
  )
  vi.stubGlobal('fetch', fetchMock)
  const release = { kind: 'release', tag: 'v8.8.8' } as const

  await expect(fetchItems(release, { channel: 'stable' })).resolves.toEqual(['Official notes'])
  await expect(fetchItems(release, { channel: 'stable', repository: 'someone/fork' })).resolves.toEqual(['Fork notes'])
  expect(fetchMock).toHaveBeenLastCalledWith(
    'https://api.github.com/repos/someone/fork/releases/tags/v8.8.8',
    expect.anything()
  )
})
