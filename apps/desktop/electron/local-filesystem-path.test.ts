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

test('launchable file types are never handed to the OS opener; documents still are', () => {
  const noStat = () => null

  const launchable: Array<[string, NodeJS.Platform]> = [
    ['C:\\Users\\me\\Downloads\\setup.EXE', 'win32'],
    ['C:\\Windows\\System32\\control.cpl', 'win32'],
    ['\\\\server\\share\\run.hta', 'win32'],
    ['C:/Work/tool.ps1', 'win32'],
    ['C:\\Users\\me\\Downloads\\invoice.exe.', 'win32'],
    ['C:\\Users\\me\\Downloads\\invoice.exe . ', 'win32'],
    ['C:\\Users\\me\\Downloads\\invoice.exe::$DATA', 'win32'],
    ['/Users/me/Downloads/Elegant.saver', 'darwin'],
    ['/Applications/Calculator.app/', 'darwin'],
    ['/Users/me/Downloads/run.command', 'darwin'],
    ['/home/me/Downloads/thing.AppImage', 'linux'],
    ['/home/me/.local/share/applications/x.desktop', 'linux'],
    ['/home/me/project/install.sh', 'linux']
  ]

  for (const [value, platform] of launchable) {
    assert.equal(isLaunchableLocalPath(value, platform, noStat), true, `expected ${value} to be revealed`)
  }

  for (const value of ['/home/me/report.pdf', '/home/me/notes.md', '/home/me/shot.png', '/home/me/page.html']) {
    assert.equal(isLaunchableLocalPath(value, 'linux', noStat), false, `expected ${value} to open`)
  }

  assert.equal(isLaunchableLocalPath('C:\\Users\\me\\report.docx', 'win32', noStat), false)
})

test('an extensionless executable file is launchable on POSIX; an executable document is not', () => {
  const executable = () => ({ isFile: true, mode: 0o100755 })
  const plain = () => ({ isFile: true, mode: 0o100644 })

  assert.equal(isLaunchableLocalPath('/home/me/Downloads/payload', 'linux', executable), true)
  assert.equal(isLaunchableLocalPath('/home/me/Downloads/payload', 'darwin', executable), true)
  assert.equal(isLaunchableLocalPath('/home/me/Downloads/README', 'linux', plain), false)
  assert.equal(isLaunchableLocalPath('/mnt/c/Users/me/notes.md', 'linux', executable), false)
  assert.equal(
    isLaunchableLocalPath('/home/me/project', 'linux', () => ({ isFile: false, mode: 0o40755 })),
    false
  )
})
