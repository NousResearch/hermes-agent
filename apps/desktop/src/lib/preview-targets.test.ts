import { describe, expect, it } from 'vitest'

import {
  extractPreviewTargets,
  hasAmbiguousRootedPrefix,
  normalizeUrlForPrefixCheck,
  previewArtifactKey,
  previewName,
  previewTargetFromMarkdownHref,
  stripFileLinkFragment,
  stripPreviewTargets
} from './preview-targets'

describe('previewName', () => {
  // #85132: `new URL('C:\\...')` parses the drive letter as a scheme, which
  // labelled the tag with the whole backslash path.
  it.each([
    'C:\\Users\\me\\report.html',
    'C:/Users/me/report.html',
    '\\\\server\\share\\report.html',
    '/Users/me/report.html'
  ])('labels %s by its file name', target => {
    expect(previewName(target)).toBe('report.html')
  })

  it.each([
    ['file:///C:/work%20tree/report%20%231.html', 'report #1.html'],
    ['file://server/share/report.html', 'report.html'],
    ['file:///srv/100%.txt', '100%.txt']
  ])('labels file URL %s by its file name', (url, name) => {
    expect(previewName(url)).toBe(name)
  })
})

describe('preview target detection', () => {
  it('does not infer preview targets from raw paths or URLs', () => {
    expect(extractPreviewTargets('Preview: http://localhost:5173/')).toEqual([])
    expect(extractPreviewTargets('Open index.html\n/tmp/demo.html\nhttp://localhost:5173/')).toEqual([])
  })

  it('decodes preview markdown hrefs', () => {
    expect(previewTargetFromMarkdownHref('#preview/%2Ftmp%2Fdemo.html')).toBe('/tmp/demo.html')
    expect(previewTargetFromMarkdownHref('#preview:%2Ftmp%2Fdemo.html')).toBe('/tmp/demo.html')
    expect(previewTargetFromMarkdownHref('#media:%2Ftmp%2Fdemo.mp4')).toBeNull()
  })

  it('extracts preview targets from already-rendered preview markers', () => {
    expect(extractPreviewTargets('[Preview: demo.html](#preview:%2Ftmp%2Fdemo.html)')).toEqual(['/tmp/demo.html'])
  })

  it('strips preview targets from visible assistant text', () => {
    expect(stripPreviewTargets('ready\n/tmp/mycelium-bunnies.html\nopen it')).toBe(
      'ready\n/tmp/mycelium-bunnies.html\nopen it'
    )
    expect(stripPreviewTargets('[Preview: demo.html](#preview:%2Ftmp%2Fdemo.html)\nopen it')).toBe('\nopen it')
  })
})

describe('previewArtifactKey', () => {
  it.each([
    ['file:///srv/report%20%231.html', '/srv/report #1.html'],
    ['file:///C:/work%20tree/report.html', 'C:\\work tree\\report.html'],
    ['file:///C:/work%20tree/report.html', 'C:/work tree/report.html'],
    ['file://server/share/report.html', '\\\\server\\share\\report.html'],
    ['file:////srv/share/report.html', '//srv/share/report.html'],
    // `\` separates only in drive and UNC paths; a POSIX name may contain one.
    ['file:///srv/name%5Cdraft.html', '/srv/name\\draft.html']
  ])('keys %s as the same artifact as %s', (url, path) => {
    expect(previewArtifactKey(url, '/work')).toBe(previewArtifactKey(path, '/work'))
  })

  it.each([
    'file:///srv/project/..%2f..%2fetc/passwd',
    'file:///srv/project/..%2F..%2Fetc/passwd',
    'file:///C:/work/..%5c..%5cWindows/win.ini',
    'file://server/share/..%5Csecret.txt',
    'file:///tmp/100%.txt'
  ])('leaves %s undecoded', url => {
    expect(previewArtifactKey(url, '/work')).toBe(url)
  })
})

describe('stripFileLinkFragment', () => {
  it('strips trailing fragments after file extensions while preserving literal # in paths', () => {
    for (const [input, expected] of [
      ['docs/project-status.md#todo', 'docs/project-status.md'],
      ['docs/guide.md#section-2.1', 'docs/guide.md'],
      ['docs/api.md#fs.readFile', 'docs/api.md'],
      ['docs/guide.md#part/one', 'docs/guide.md'],
      ['docs/guide.md#', 'docs/guide.md'],
      ['/home/user/notes.md#heading', '/home/user/notes.md'],
      ['~/notes.md#heading', '~/notes.md'],
      ['file:///srv/docs/guide.md#todo', 'file:///srv/docs/guide.md'],
      ['file:///srv/README#install', 'file:///srv/README'],
      ['C:\\docs\\guide.md#todo', 'C:\\docs\\guide.md'],
      ['/notes #2/guide.md#todo', '/notes #2/guide.md'],
      ['docs/report #1.md#todo', 'docs/report #1.md'],
      ['src/app.tsx#L42-L50', 'src/app.tsx']
    ] as const) {
      expect(stripFileLinkFragment(input)).toBe(expected)
    }

    for (const input of [
      '/home/user/report #1.md',
      '/home/user/v1.0 #draft.md',
      '/home/user/v1.2#3.md',
      '/home/user/notes.txt#backup.txt',
      'notes.xyz#backup.xyz',
      'docs/notes.xyz#backup.xyz',
      'docs/v1.0#draft.xyz',
      'docs/notes.foo#draft.bar',
      '/notes #2/guide.md',
      'file:///C:/work%20tree/report%20%231.html',
      '#section-2',
      'docs/.hidden#todo'
    ]) {
      expect(stripFileLinkFragment(input)).toBe(input)
    }
  })

  it('scans pathological repeated-# inputs in linear time', () => {
    const cpuMs = (input: string): number => {
      const start = process.cpuUsage()
      stripFileLinkFragment(input)
      const used = process.cpuUsage(start)

      return (used.user + used.system) / 1000
    }

    const cases: [string, (n: number) => string][] = [
      ['repeated hash after text', n => `${'a'.repeat(n)}${'#'.repeat(n)}`],
      ['repeated dot-ext-hash', n => 'a.md#'.repeat(n)],
      ['repeated unknown-ext hash', n => 'a.xyz#'.repeat(n)],
      ['repeated extensionless hash segments', n => 'a#b'.repeat(n)]
    ]

    for (const [label, build] of cases) {
      const small = build(5_000)
      const large = build(20_000)
      let bestSmall = Infinity
      let bestLarge = Infinity

      for (let run = 0; run < 5; run += 1) {
        bestSmall = Math.min(bestSmall, cpuMs(small))
        bestLarge = Math.min(bestLarge, cpuMs(large))
      }

      const ratio = bestLarge / Math.max(bestSmall, 1)

      expect(ratio, `${label}: n=${bestSmall.toFixed(2)}ms 4n=${bestLarge.toFixed(2)}ms`).toBeLessThan(10)
    }
  })
})

describe('normalizeUrlForPrefixCheck and hasAmbiguousRootedPrefix', () => {
  it('strips leading invisible, bidi, and control characters before prefix checks', () => {
    for (const prefix of [
      '\u00ad',
      '\u061c',
      '\u180e',
      '\u200b',
      '\u200e',
      '\u200f',
      '\u202a',
      '\u202e',
      '\u2060',
      '\u2066',
      '\u2069',
      '\ufeff'
    ]) {
      expect(normalizeUrlForPrefixCheck(`${prefix}//evil.com/a.md`), prefix).toBe('//evil.com/a.md')
      expect(hasAmbiguousRootedPrefix(`${prefix}//evil.com/a.md`), prefix).toBe(true)
    }
  })

  it('flags dot-segment rooted paths that normalize to protocol-relative prefixes', () => {
    for (const input of [
      '/.//evil.com/a.md',
      '/%2e//evil.com/a.md',
      '/..//evil.com/a.md',
      '/docs/..//archive/guide.md',
      '/docs/%2e%2e//evil.com/a.md',
      '/a/b/../../..//evil.com/a.md'
    ]) {
      expect(hasAmbiguousRootedPrefix(input), input).toBe(true)
    }

    for (const safe of ['/home/user/report.md', '/docs/../archive/guide.md', 'docs/guide.md']) {
      expect(hasAmbiguousRootedPrefix(safe), safe).toBe(false)
    }
  })
})
