import { describe, expect, it } from 'vitest'

import { fileUrlToNativePath, lineReference, pathToFileUrl } from './file-url'

describe('fileUrlToNativePath', () => {
  it.each([
    ['file:///srv/report.html', '/srv/report.html'],
    ['file:///srv/report%20%231%3F.html', '/srv/report #1?.html'],
    ['file:///srv/100%25.txt', '/srv/100%.txt'],
    ['file:///srv/r%C3%A9sum%C3%A9.md', '/srv/résumé.md'],
    ['file:///srv/clip.mp4?download=1#t=30', '/srv/clip.mp4'],
    ['file://localhost/srv/report.html', '/srv/report.html'],
    ['FILE:///srv/report.html', '/srv/report.html'],
    // No host: a POSIX double-slash path, not UNC.
    ['file:////srv/share/report.html', '//srv/share/report.html'],
    // `\` separates only in drive and UNC paths; a POSIX name may contain one.
    ['file:///srv/name%5Cdraft.html', '/srv/name\\draft.html']
  ])('reads POSIX URL %s as %s', (url, path) => {
    expect(fileUrlToNativePath(url)).toBe(path)
  })

  it.each([
    ['file:///C:/work%20tree/report.html', 'C:\\work tree\\report.html'],
    ['file:///c:/Users/me/100%25.txt', 'c:\\Users\\me\\100%.txt'],
    ['file://localhost/C:/work/report.html', 'C:\\work\\report.html'],
    ['file:///C|/work/report.html', 'C:\\work\\report.html'],
    // `pathToFileUrl` encodes the drive colon; the decoded path still names a drive.
    ['file:///C%3A/work/report.html', 'C:\\work\\report.html'],
    ['file:///D:/a/../b/report.html', 'D:\\b\\report.html']
  ])('reads drive URL %s as %s', (url, path) => {
    expect(fileUrlToNativePath(url)).toBe(path)
  })

  it.each([
    ['file://server/share/report%20%231.html', '\\\\server\\share\\report #1.html'],
    ['file://NAS.example/share/report.html', '\\\\nas.example\\share\\report.html'],
    ['file://10.0.0.5/share/report.html', '\\\\10.0.0.5\\share\\report.html']
  ])('reads UNC URL %s as %s', (url, path) => {
    expect(fileUrlToNativePath(url)).toBe(path)
  })

  it.each([
    'file:///srv/project/..%2f..%2fetc/passwd',
    'file:///srv/project/..%2F..%2Fetc/passwd',
    'file:///C:/work/..%2f..%2fWindows/win.ini',
    'file:///C:/work/..%5c..%5cWindows/win.ini',
    'file:///C%3A%5CWindows/win.ini',
    'file://server/share/..%5Csecret.txt'
  ])('refuses the encoded separator in %s', url => {
    expect(fileUrlToNativePath(url)).toBeNull()
  })

  // A reader that decodes the path once more (the gateway does, for a path missing as written)
  // must not find another folder in it: a separator or a dot-segment still encoded after decoding
  // is refused like an encoded one.
  it.each([
    'file:///srv/project/..%252f..%252fetc/passwd',
    'file:///srv/project/..%252F..%252Fetc/passwd',
    'file:///srv/project/%252e%252e/etc/passwd',
    'file:///srv/project/%252E%252E%252Fetc/passwd',
    'file:///srv/project/%252e/report.html',
    'file:///C:/work/..%255c..%255cWindows/win.ini',
    'file:///C:/work/%252e%252e/Windows/win.ini',
    'file://server/share/%252e%252e/secret.txt'
  ])('refuses %s, whose decoded path still encodes a separator or a dot-segment', url => {
    expect(fileUrlToNativePath(url)).toBeNull()
  })

  it.each([
    ['file:///srv/100%2525.txt', '/srv/100%25.txt'],
    ['file:///srv/a%252eb.txt', '/srv/a%2eb.txt'],
    ['file:///srv/name%255Cdraft.html', '/srv/name%5Cdraft.html']
  ])('keeps a POSIX name that only spells a percent sequence: %s', (url, path) => {
    expect(fileUrlToNativePath(url)).toBe(path)
  })

  it.each(['file:///tmp/100%.txt', 'file:///tmp/%E0%A4%A.txt', 'file://%invalid/clip.mp4', 'not a url', '', 'file'])(
    'refuses malformed input %j',
    value => {
      expect(fileUrlToNativePath(value)).toBeNull()
    }
  )

  it.each(['https://example.com/report.html', 'blob:file:///srv/report.html', 'C:\\work\\report.html'])(
    'refuses non-file URL %s',
    value => {
      expect(fileUrlToNativePath(value)).toBeNull()
    }
  )
})

describe('pathToFileUrl', () => {
  it.each([
    ['/srv/report #1?.html', 'file:///srv/report%20%231%3F.html'],
    ['C:\\work tree\\report.html', 'file:///C%3A/work%20tree/report.html'],
    ['\\\\server\\share\\report.html', 'file://server/share/report.html'],
    ['https://example.com/page.html', 'https://example.com/page.html'],
    ['data:text/html;base64,PGgxPg==', 'data:text/html;base64,PGgxPg==']
  ])('converts %s to %s', (input, expected) => {
    expect(pathToFileUrl(input)).toBe(expected)
  })
})

describe('lineReference', () => {
  it.each([
    ['src/main.py:42', 'src/main.py', 42, 42],
    ['src/main.py:42:3', 'src/main.py', 42, 42],
    ['src/main.py:42-58', 'src/main.py', 42, 58],
    ['src/main.py#L42', 'src/main.py', 42, 42],
    ['src/main.py#L42-L58', 'src/main.py', 42, 58],
    ['src/main.py#L58-42', 'src/main.py', 42, 58],
    ['src/main.py:0', 'src/main.py', 1, 1],
    ['file:///w/main.py:42', 'file:///w/main.py', 42, 42],
    ['file:///w/main.py#L42-L58', 'file:///w/main.py', 42, 58]
  ])('%s', (link, path, start, end) => {
    expect(lineReference(link)).toEqual({ end, path, start })
  })

  it.each([
    'src/main.py',
    'guide.md#install',
    'report.pdf#page=3',
    'C:\\work\\main.py',
    ':42',
    'http://localhost:5173',
    'https://example.org/a#L3',
    'file:///work/report.html?time=12:30',
    'file:///work/report.html#section:3'
  ])('%s has none', link => {
    expect(lineReference(link)).toBeNull()
  })
})
