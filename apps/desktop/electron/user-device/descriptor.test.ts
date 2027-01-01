import { join } from 'node:path'

import { describe, expect, it } from 'vitest'

import { type DescriptorHost, detectDeviceFacts, shellPath } from './descriptor'

function host(overrides: Partial<DescriptorHost>): DescriptorHost {
  return {
    appVersion: '1.2.3',
    arch: 'x64',
    cores: 8,
    cpuModel: 'Test CPU',
    env: {},
    exists: () => false,
    findOnPath: () => null,
    hermesToolsDirs: [],
    home: '/home/me',
    hostname: 'box',
    memoryBytes: 32 * 2 ** 30,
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

// The app joins these paths with this computer's separator, whichever system the host describes.
const installedDriver = (root: string, version: string) => join(root, `cua-driver-${version}-linux-x64`, 'cua-driver')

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
        exists: file => file === '/bin/bash' || file === installedDriver('/h/tools', '0.52.0'),
        hermesToolsDirs: ['/h/tools'],
        readText: () => 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 26.04 LTS"\n',
        readdir: () => ['cua-driver-0.21.0-linux-x64', 'cua-driver-0.52.0-linux-x64']
      }),
      'd'
    )

    expect(facts.descriptor).toMatchObject({ computer_use: true, os_version: 'Ubuntu 26.04 LTS', shell: '/bin/bash' })
    expect(facts.cuaDriver).toBe(installedDriver('/h/tools', '0.52.0'))
  })

  it('prefers the pinned PM cua-driver over a stale one on PATH', () => {
    const pinned = installedDriver('/h/tools', '0.52.0')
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
    const bundled = installedDriver('/app/resources/agent-payload/tools', '0.52.0')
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
    const bundled = installedDriver('/app/resources/agent-payload/tools', '0.52.0')
    const leftover = installedDriver('/h/tools', '0.21.0')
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
    const pinned = installedDriver('/h/tools', '0.52.0')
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

describe('hardware', () => {
  const smi = (memory: string) =>
    host({ findOnPath: name => (name === 'nvidia-smi' ? '/usr/bin/nvidia-smi' : null), run: () => `NVIDIA X, ${memory}\n` })

  it('reads each Windows adapter with its own memory and skips virtual ones', () => {
    const key = String.raw`HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}`
    const rows = (name: string, type: string, values: string[]) =>
      values.map((value, i) => `\r\n${key}\\000${i}\r\n    ${name}    ${type}    ${value}\r\n`).join('')

    const facts = detectDeviceFacts(
      host({
        platform: 'win32',
        run: (_file, args) =>
          args.includes('DriverDesc')
            ? rows('DriverDesc', 'REG_SZ', ['NVIDIA GeForce RTX 4090', 'AMD Radeon(TM) Graphics', 'Remote Display'])
            : rows('HardwareInformation.qwMemorySize', 'REG_QWORD', ['0x5ff400000', '0x80000000'])
      }),
      'd'
    )

    expect(facts.descriptor.hardware).toEqual({
      cores: 8,
      cpu: 'Test CPU',
      gpus: ['NVIDIA GeForce RTX 4090 (24 GB)', 'AMD Radeon(TM) Graphics (2 GB)'],
      memory_gb: 32
    })
  })

  it('says when a GPU shares the machine memory, and still offers the computer when nothing can be read', () => {
    const gpus = (from: DescriptorHost) => detectDeviceFacts(from, 'd').descriptor.hardware?.gpus
    const fails = () => {
      throw new Error('no such tool')
    }

    expect(gpus(smi('24564'))).toEqual(['NVIDIA X (24 GB)'])
    expect(gpus(smi('[N/A]'))).toEqual(['NVIDIA X (shared memory)'])
    expect(gpus(host({ arch: 'arm64', cpuModel: 'Apple M4', platform: 'darwin' }))).toEqual([
      'Apple M4 GPU (shared memory)'
    ])
    expect(gpus(host({ findOnPath: () => 'x', platform: 'linux', readdir: fails, run: fails }))).toEqual([])
  })
})

describe('shellPath', () => {
  it('maps a drive root and leaves POSIX paths alone', () => {
    expect(shellPath('D:\\', 'win32')).toBe('/d')
    expect(shellPath('/Users/me', 'darwin')).toBe('/Users/me')
  })
})
