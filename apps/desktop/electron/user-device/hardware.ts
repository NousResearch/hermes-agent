// This computer's CPU, memory and GPUs, as the agent reads them to decide which machine takes a job.
import path from 'node:path'

import type { UserDeviceDescriptor } from '../../../shared/src/user-device'

export type DeviceHardware = NonNullable<UserDeviceDescriptor['hardware']>

export interface HardwareHost {
  platform: NodeJS.Platform
  arch: string
  env: NodeJS.ProcessEnv
  cpuModel: string
  cores: number
  memoryBytes: number
  readdir: (dir: string) => string[]
  readText: (file: string) => string
  run: (file: string, args: string[]) => string
  findOnPath: (command: string) => null | string
}

const GIB = 2 ** 30
const DISPLAY_CLASS = String.raw`HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}`
const DRM = '/sys/class/drm'
const AMD_VENDOR = '0x1002'

const withMemory = (name: string, bytes: number) =>
  bytes > 0 ? `${name} (${Math.max(1, Math.round(bytes / GIB))} GB)` : name

/** `reg query /s /v <name>` output as display adapter key -> value. */
function registryValues(host: HardwareHost, name: string): Map<string, string> {
  const reg = path.win32.join(host.env.SystemRoot || String.raw`C:\Windows`, 'System32', 'reg.exe')
  const values = new Map<string, string>()
  let key = ''

  for (const line of host.run(reg, ['query', DISPLAY_CLASS, '/s', '/v', name]).split(/\r?\n/)) {
    const value = /^\s+\S+\s+REG_\w+\s+(.*)$/.exec(line)

    if (line.startsWith('HKEY_')) {
      key = line.trim()
    } else if (value) {
      values.set(key, value[1].trim())
    }
  }

  return values
}

/** Only adapters the driver gave a memory size: remote-display and virtual ones have none. */
function windowsGpus(host: HardwareHost): string[] {
  const memory = registryValues(host, 'HardwareInformation.qwMemorySize')
  const names = registryValues(host, 'DriverDesc')

  return [...names].flatMap(([key, name]) => (memory.has(key) ? [withMemory(name, Number(memory.get(key)))] : []))
}

/** An NVIDIA GPU that uses the machine's own memory reports `[N/A]` for its size. */
function nvidiaGpus(host: HardwareHost): string[] {
  const smi = host.findOnPath('nvidia-smi')

  if (!smi) {
    return []
  }

  return host
    .run(smi, ['--query-gpu=name,memory.total', '--format=csv,noheader,nounits'])
    .split('\n')
    .flatMap(line => {
      const parsed = /^(.+), (\S+)$/.exec(line.trim())

      if (!parsed) {
        return []
      }

      const mib = Number(parsed[2])

      return [mib > 0 ? withMemory(parsed[1], mib * 2 ** 20) : `${parsed[1]} (shared memory)`]
    })
}

function amdGpus(host: HardwareHost): string[] {
  return host
    .readdir(DRM)
    .filter(card => /^card\d+$/.test(card))
    .map(card => `${DRM}/${card}/device`)
    .filter(device => attempt(() => host.readText(`${device}/vendor`).trim() === AMD_VENDOR, false))
    .map(device =>
      withMemory(
        'AMD GPU',
        attempt(() => Number(host.readText(`${device}/mem_info_vram_total`)), 0)
      )
    )
}

/** A fact that cannot be read is left out; it never stops the computer from being offered. */
function attempt<T>(read: () => T, fallback: T): T {
  try {
    return read()
  } catch {
    return fallback
  }
}

function gpus(host: HardwareHost, cpu: string): string[] {
  if (host.platform === 'win32') {
    return attempt(() => windowsGpus(host), [])
  }

  if (host.platform === 'darwin') {
    return host.arch === 'arm64' && cpu ? [`${cpu} GPU (shared memory)`] : []
  }

  return [...attempt(() => nvidiaGpus(host), []), ...attempt(() => amdGpus(host), [])]
}

export function detectHardware(host: HardwareHost): DeviceHardware {
  const cpu = host.cpuModel === 'unknown' ? '' : host.cpuModel.trim()

  return {
    cores: host.cores,
    cpu,
    gpus: gpus(host, cpu).slice(0, 16),
    memory_gb: Math.round(host.memoryBytes / GIB)
  }
}
