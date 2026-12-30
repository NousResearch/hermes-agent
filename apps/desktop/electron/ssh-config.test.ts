import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import { collectSshConfigHosts, parseSshConfigHosts, parseSshConfigIncludes, parseSshGOutput } from './ssh-config'

test('parseSshConfigHosts keeps literal aliases and drops wildcard/negated patterns', () => {
  const cfg = [
    'Host devbox',
    '  HostName 10.0.0.5',
    'Host *.internal prod !staging glob*',
    'Host alpha beta',
    '# Host commented-out',
    'host lower-case'
  ].join('\n')

  assert.deepEqual(parseSshConfigHosts(cfg), ['devbox', 'prod', 'alpha', 'beta', 'lower-case'])
})

test('parseSshConfigHosts de-duplicates', () => {
  assert.deepEqual(parseSshConfigHosts('Host box\nHost box\nHost box other'), ['box', 'other'])
})

test('parseSshConfigIncludes extracts include tokens', () => {
  const cfg = 'Include ~/.ssh/config.d/*\nInclude work_hosts personal_hosts\n# Include ignored'
  assert.deepEqual(parseSshConfigIncludes(cfg), ['~/.ssh/config.d/*', 'work_hosts', 'personal_hosts'])
})

test('collectSshConfigHosts follows Include directives (read-only)', () => {
  const files = {
    '/home/u/.ssh/config': 'Host main\nInclude work\nInclude ~/abs_inc',
    '/home/u/.ssh/work': 'Host work-box\nInclude nested',
    '/home/u/.ssh/nested': 'Host deep',
    '/home/u/abs_inc': 'Host home-abs'
  }

  const hosts = collectSshConfigHosts('/home/u/.ssh/config', {
    homeDir: '/home/u',
    readFile: p => files[p.replaceAll(path.sep, '/')] ?? null
  })

  assert.deepEqual(hosts.sort(), ['deep', 'home-abs', 'main', 'work-box'].sort())
})

test('collectSshConfigHosts tolerates a missing config file', () => {
  assert.deepEqual(collectSshConfigHosts('/nope/config', { homeDir: '/home/u', readFile: () => null }), [])
})

test('collectSshConfigHosts does not loop on a self-include cycle', () => {
  const files = {
    '/home/u/.ssh/config': 'Host a\nInclude loop',
    '/home/u/.ssh/loop': 'Host b\nInclude config' // points back at config
  }

  const hosts = collectSshConfigHosts('/home/u/.ssh/config', {
    homeDir: '/home/u',
    readFile: p => files[p.replaceAll(path.sep, '/')] ?? null
  })

  assert.deepEqual(hosts.sort(), ['a', 'b'])
})

test('collectSshConfigHosts expands globbed includes via injected globSync', () => {
  const files = {
    '/home/u/.ssh/config': 'Host root\nInclude config.d/*',
    '/home/u/.ssh/config.d/10-work': 'Host work',
    '/home/u/.ssh/config.d/20-home': 'Host home'
  }

  const hosts = collectSshConfigHosts('/home/u/.ssh/config', {
    homeDir: '/home/u',
    readFile: p => files[p.replaceAll(path.sep, '/')] ?? null,
    globSync: pattern =>
      pattern.replaceAll(path.sep, '/').endsWith('config.d/*')
        ? ['/home/u/.ssh/config.d/10-work', '/home/u/.ssh/config.d/20-home']
        : [pattern]
  })

  assert.deepEqual(hosts.sort(), ['home', 'root', 'work'].sort())
})

test('collectSshConfigHosts reads a config split into config.d files on disk', () => {
  const homeDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ssh-config-'))

  try {
    fs.mkdirSync(path.join(homeDir, '.ssh', 'config.d'), { recursive: true })
    fs.writeFileSync(
      path.join(homeDir, '.ssh', 'config'),
      'Include config.d/*.conf\nInclude missing.d/*\nHost laptop\n'
    )
    fs.writeFileSync(path.join(homeDir, '.ssh', 'config.d', '10-work.conf'), 'Host work\n')
    fs.writeFileSync(path.join(homeDir, '.ssh', 'config.d', '20-lab.conf'), 'Host lab\n')
    fs.writeFileSync(path.join(homeDir, '.ssh', 'config.d', 'notes.txt'), 'Host not-included\n')

    assert.deepEqual(collectSshConfigHosts('', { homeDir }), ['laptop', 'work', 'lab'])
  } finally {
    fs.rmSync(homeDir, { force: true, recursive: true })
  }
})

test('Keyword=value, quoted arguments, trailing comments and CRLF parse like OpenSSH', () => {
  const cfg = 'Host = build\r\nHost=ci "nas" # old-name\r\n  HostName=10.0.0.5\r\n'

  assert.deepEqual(parseSshConfigHosts(cfg), ['build', 'ci', 'nas'])
  assert.deepEqual(parseSshConfigIncludes('Include="~/My Configs/ssh" extra'), ['~/My Configs/ssh', 'extra'])
})

test('parseSshGOutput pulls hostname/user/port/identityfile', () => {
  const out = [
    'host devbox',
    'hostname 10.0.0.5',
    'user alice',
    'port 2222',
    'identityfile ~/.ssh/id_ed25519',
    'forwardagent no'
  ].join('\n')

  assert.deepEqual(parseSshGOutput(out), {
    hostname: '10.0.0.5',
    user: 'alice',
    port: 2222,
    identityFile: '~/.ssh/id_ed25519'
  })
})

test('parseSshGOutput takes the FIRST identityfile and tolerates missing keys', () => {
  const out = 'hostname box\nidentityfile ~/.ssh/a\nidentityfile ~/.ssh/b'
  const parsed = parseSshGOutput(out)
  assert.equal(parsed.identityFile, '~/.ssh/a')
  assert.equal(parsed.user, null)
  assert.equal(parsed.port, null)
})
