import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  absolutizeProtocolRelativeUrl,
  isLaunchableLocalPath,
  looksLikeLocalFilesystemPath
} from './local-filesystem-path'

test('recognizes every bare local filesystem path shape', () => {
  for (const value of [
    '/tmp/report.pdf',
    '///tmp/foo',
    '~/logs/desktop.log',
    'C:\\Users\\x\\a.md',
    'C:/Work/report.html',
    '\\\\server\\share\\a.md'
  ]) {
    assert.equal(looksLikeLocalFilesystemPath(value), true, `expected ${value} to be a local path`)
  }
})

test('does not claim URLs, relative names, or scheme-ful input', () => {
  for (const value of [
    '',
    'hermes-support-slack.png',
    'https://example.com',
    'file:///tmp/report.pdf',
    'mailto:a@b.c',
    '//cdn.example.com/img.png'
  ]) {
    assert.equal(looksLikeLocalFilesystemPath(value), false, `expected ${value} NOT to be a local path`)
  }
})

test('absolutizes protocol-relative URLs as https and leaves everything else alone', () => {
  assert.equal(absolutizeProtocolRelativeUrl('//cdn.example.com/img.png'), 'https://cdn.example.com/img.png')
  assert.equal(absolutizeProtocolRelativeUrl('///tmp/foo'), '///tmp/foo')
  assert.equal(absolutizeProtocolRelativeUrl('https://example.com'), 'https://example.com')
})

test('launchable file types are never handed to the OS opener; documents still are', async () => {
  const noStat = () => null
  const noLink = () => null

  const launchable: Array<[string, NodeJS.Platform]> = [
    ['C:\\Users\\me\\Downloads\\setup.EXE', 'win32'],
    ['C:\\Windows\\System32\\control.cpl', 'win32'],
    ['\\\\server\\share\\run.hta', 'win32'],
    ['C:/Work/tool.ps1', 'win32'],
    ['C:\\Users\\me\\Downloads\\invoice.exe.', 'win32'],
    ['C:\\Users\\me\\Downloads\\invoice.exe . ', 'win32'],
    ['C:\\Users\\me\\Downloads\\invoice.exe::$DATA', 'win32'],
    ['/Users/me/Downloads/Elegant.saver', 'darwin'],
    ['/Users/me/Downloads/Open.term', 'darwin'],
    ['C:\\Users\\me\\Downloads\\payload.shs', 'win32'],
    ['C:\\Users\\me\\Downloads\\update.msu', 'win32'],
    ['/Applications/Calculator.app/', 'darwin'],
    ['/Users/me/Downloads/run.command', 'darwin'],
    ['/home/me/Downloads/thing.AppImage', 'linux'],
    ['/home/me/.local/share/applications/x.desktop', 'linux'],
    ['/home/me/project/install.sh', 'linux']
  ]

  for (const [value, platform] of launchable) {
    assert.equal(await isLaunchableLocalPath(value, platform, noStat, noLink), true, `expected ${value} to be revealed`)
  }

  for (const value of ['/home/me/report.pdf', '/home/me/notes.md', '/home/me/shot.png', '/home/me/page.html']) {
    assert.equal(await isLaunchableLocalPath(value, 'linux', noStat, noLink), false, `expected ${value} to open`)
  }

  assert.equal(await isLaunchableLocalPath('C:\\Users\\me\\report.docx', 'win32', noStat, noLink), false)
})

test('a location, profile or library file is revealed like the shortcut types beside it', async () => {
  const noStat = () => null
  const noLink = () => null

  // Siblings of .webloc / .url / .lnk: opening one follows the target it names
  // (a URL, another file, a network share) or starts an installer for it.
  const pointers: [string, NodeJS.Platform][] = [
    ['/Users/me/Downloads/open.inetloc', 'darwin'],
    ['/Users/me/Downloads/open.fileloc', 'darwin'],
    ['/Users/me/Downloads/share.afploc', 'darwin'],
    ['/Users/me/Downloads/host.vncloc', 'darwin'],
    ['/Users/me/Downloads/site.ftploc', 'darwin'],
    ['/Users/me/Downloads/mail.mailloc', 'darwin'],
    ['/Users/me/Downloads/wifi.mobileconfig', 'darwin'],
    ['/Users/me/Downloads/app.mobileprovision', 'darwin'],
    ['/Users/me/Downloads/dev.provisionprofile', 'darwin'],
    ['C:\\Users\\me\\Downloads\\site.website', 'win32'],
    ['C:\\Users\\me\\Downloads\\docs.library-ms', 'win32'],
    ['C:\\Users\\me\\Downloads\\find.search-ms', 'win32'],
    ['C:\\Users\\me\\Downloads\\find.searchConnector-ms', 'win32'],
    ['C:\\Users\\me\\Downloads\\fix.diagcab', 'win32']
  ]

  for (const name of ['report.pdf', 'photo.png', 'notes.txt', 'Documents']) {
    assert.equal(await isLaunchableLocalPath(`/Users/me/${name}`, 'darwin', noStat, noLink), false)
  }

  for (const [value, platform] of pointers) {
    assert.equal(await isLaunchableLocalPath(value, platform, noStat, noLink), true, `expected ${value} to be revealed`)
  }
})

test('an extensionless executable file is launchable on POSIX; an executable document is not', async () => {
  const executable = () => ({ isFile: true, mode: 0o100755 })
  const plain = () => ({ isFile: true, mode: 0o100644 })

  assert.equal(await isLaunchableLocalPath('/home/me/Downloads/payload', 'linux', executable), true)
  assert.equal(await isLaunchableLocalPath('/home/me/Downloads/payload', 'darwin', executable), true)
  assert.equal(await isLaunchableLocalPath('/home/me/Downloads/README', 'linux', plain), false)
  assert.equal(await isLaunchableLocalPath('/mnt/c/Users/me/notes.md', 'linux', executable), false)
  assert.equal(
    await isLaunchableLocalPath('/home/me/project', 'linux', () => ({ isFile: false, mode: 0o40755 })),
    false
  )
})

test('a symlink is judged by the target the OS opener follows', async () => {
  const plain = () => ({ isFile: true, mode: 0o100644 })
  const toApp = () => '/Applications/Tool.app'
  const toExecutable = () => '/home/me/bin/payload'
  const executable = () => ({ isFile: true, mode: 0o100755 })
  const toDocument = () => '/home/me/docs/report.pdf'

  assert.equal(await isLaunchableLocalPath('/Users/me/notes.pdf', 'darwin', plain, toApp), true)
  assert.equal(await isLaunchableLocalPath('/home/me/notes.pdf', 'linux', executable, toExecutable), true)
  assert.equal(await isLaunchableLocalPath('/home/me/latest', 'linux', executable, toDocument), false)
})
