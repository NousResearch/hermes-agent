import { describe, expect, it } from 'vitest'

import { type DescriptorHost, detectDeviceFacts, shellPath } from './descriptor'

function host(overrides: Partial<DescriptorHost>): DescriptorHost {
  return {
    appVersion: '1.2.3',
    arch: 'x64',
    env: {},
    exists: () => false,
    findOnPath: () => null,
    hermesToolsDirs: [],
    home: '/home/me',
    hostname: 'box',
    platform: 'linux',
    readText: () => '',
    readdir: () => [],
    release: '6.8.0',
    run: () => '',
    tmpdir: '/tmp',
    username: 'me',
    version: '',
    ...overrides
  }
}

describe('detectDeviceFacts', () => {
  it('describes Windows with Git Bash in shell path form', () => {
    const bash = 'C:\\Program Files\\Git\\bin\\bash.exe'
    const facts = detectDeviceFacts(
      host({
        env: { LOCALAPPDATA: 'C:\\Users\\me\\AppData\\Local', ProgramFiles: 'C:\\Program Files' },
        exists: file => file === bash || file === 'C:\\Program Files\\Git\\cmd\\git.exe',
        home: 'C:\\Users\\me',
        platform: 'win32',
        release: '10.0.22631',
        tmpdir: 'C:\\Users\\me\\AppData\\Local\\Temp',
        version: 'Windows 10 Pro'
      }),
      'dev-1'
    )

    expect(facts.shellExecutable).toBe(bash)
    expect(facts.descriptor).toMatchObject({
      cwd: '/c/Users/me',
      home: 'C:\\Users\\me',
      os: 'windows',
      os_version: 'Windows 11 Pro (build 10.0.22631)',
      shell_available: true,
      temp_dir: '/c/Users/me/AppData/Local/Temp'
    })
  })

  it('reports Windows without Git for Windows as unable to run commands', () => {
    const facts = detectDeviceFacts(host({ platform: 'win32', release: '10.0.19045', version: 'Windows 10 Home' }), 'd')

    expect(facts.shellExecutable).toBeNull()
    expect(facts.descriptor).toMatchObject({ os_version: 'Windows 10 Home (build 10.0.19045)', shell_available: false })
  })

  it('never offers a bare /bin/sh: without bash the computer cannot run commands', () => {
    const facts = detectDeviceFacts(host({ exists: file => file === '/bin/sh' }), 'd')

    expect(facts.shellExecutable).toBeNull()
    expect(facts.descriptor).toMatchObject({ shell_available: false })
  })

  it('finds bash on PATH when it is not in /bin or /usr/bin', () => {
    const bash = '/run/current-system/sw/bin/bash'
    const facts = detectDeviceFacts(host({ findOnPath: name => (name === 'bash' ? bash : null) }), 'd')

    expect(facts.descriptor).toMatchObject({ shell: bash, shell_available: true })
  })

  it('reads the Linux name from os-release and finds a PM-installed cua-driver', () => {
    const facts = detectDeviceFacts(
      host({
        exists: file => file === '/bin/bash' || file === '/h/tools/cua-driver-0.52.0-linux-x64/cua-driver',
        hermesToolsDirs: ['/h/tools'],
        readText: () => 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 26.04 LTS"\n',
        readdir: () => ['cua-driver-0.21.0-linux-x64', 'cua-driver-0.52.0-linux-x64']
      }),
      'd'
    )

    expect(facts.descriptor).toMatchObject({ computer_use: true, os_version: 'Ubuntu 26.04 LTS', shell: '/bin/bash' })
    expect(facts.cuaDriver).toBe('/h/tools/cua-driver-0.52.0-linux-x64/cua-driver')
  })

  it('prefers the pinned PM cua-driver over a stale one on PATH', () => {
    const pinned = '/h/tools/cua-driver-0.52.0-linux-x64/cua-driver'
    const facts = detectDeviceFacts(
      host({
        exists: file => file === '/bin/bash' || file === pinned,
        findOnPath: name => (name === 'cua-driver' ? '/home/me/.local/bin/cua-driver' : null),
        hermesToolsDirs: ['/h/tools'],
        readdir: () => ['cua-driver-0.52.0-linux-x64']
      }),
      'd'
    )

    expect(facts.cuaDriver).toBe(pinned)
  })

  it('finds the cua-driver bundled with the app when no Hermes tools dir has one', () => {
    const bundled = '/app/resources/agent-payload/tools/cua-driver-0.52.0-linux-x64/cua-driver'
    const facts = detectDeviceFacts(
      host({
        bundledToolsDir: '/app/resources/agent-payload/tools',
        exists: file => file === '/bin/bash' || file === bundled,
        hermesToolsDirs: ['/h/tools'],
        readdir: root => (root === '/app/resources/agent-payload/tools' ? ['cua-driver-0.52.0-linux-x64'] : [])
      }),
      'd'
    )

    expect(facts.descriptor).toMatchObject({ computer_use: true })
    expect(facts.cuaDriver).toBe(bundled)
  })

  it('prefers the bundled cua-driver over an older PM copy left in a Hermes tools dir', () => {
    const bundled = '/app/resources/agent-payload/tools/cua-driver-0.52.0-linux-x64/cua-driver'
    const leftover = '/h/tools/cua-driver-0.21.0-linux-x64/cua-driver'
    const facts = detectDeviceFacts(
      host({
        bundledToolsDir: '/app/resources/agent-payload/tools',
        exists: file => file === '/bin/bash' || file === bundled || file === leftover,
        hermesToolsDirs: ['/h/tools'],
        readdir: root =>
          root === '/app/resources/agent-payload/tools'
            ? ['cua-driver-0.52.0-linux-x64']
            : ['cua-driver-0.21.0-linux-x64']
      }),
      'd'
    )

    expect(facts.cuaDriver).toBe(bundled)
  })

  it('falls back to the Hermes tools dir when the bundled payload has no cua-driver', () => {
    const pinned = '/h/tools/cua-driver-0.52.0-linux-x64/cua-driver'
    const facts = detectDeviceFacts(
      host({
        bundledToolsDir: '/app/resources/agent-payload/tools',
        exists: file => file === '/bin/bash' || file === pinned,
        hermesToolsDirs: ['/h/tools'],
        readdir: root => (root === '/h/tools' ? ['cua-driver-0.52.0-linux-x64'] : ['python-3.14.9-linux-x64'])
      }),
      'd'
    )

    expect(facts.cuaDriver).toBe(pinned)
  })

  it('names macOS from sw_vers', () => {
    const facts = detectDeviceFacts(
      host({ exists: f => f === '/bin/bash', platform: 'darwin', run: () => '15.2\n' }),
      'd'
    )

    expect(facts.descriptor.os_version).toBe('macOS 15.2')
  })
})

describe('shellPath', () => {
  it('maps a drive root and leaves POSIX paths alone', () => {
    expect(shellPath('D:\\', 'win32')).toBe('/d')
    expect(shellPath('/Users/me', 'darwin')).toBe('/Users/me')
  })
})
