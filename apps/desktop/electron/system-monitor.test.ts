import { EventEmitter } from 'node:events'

import { describe, expect, it } from 'vitest'

import { openSystemMonitor, type SpawnFn, systemMonitorCandidates } from './system-monitor'

// A child that either starts or fails the way node reports a missing binary:
// an async 'error' event, never a throw from spawn().
function fakeSpawn(installed: ReadonlySet<string>) {
  const calls: string[] = []

  const spawn: SpawnFn = command => {
    calls.push(command)
    const child = Object.assign(new EventEmitter(), { unref: () => undefined })

    queueMicrotask(() => {
      if (installed.has(command)) {
        child.emit('spawn')
      } else {
        child.emit('error', Object.assign(new Error(`spawn ${command} ENOENT`), { code: 'ENOENT' }))
      }
    })

    return child as unknown as ReturnType<SpawnFn>
  }

  return { calls, spawn }
}

describe('system monitor door', () => {
  it('opens the OS tool on Windows and macOS', async () => {
    const windows = fakeSpawn(new Set(['taskmgr.exe']))
    expect(await openSystemMonitor('win32', windows.spawn)).toEqual({ ok: true })
    expect(windows.calls).toEqual(['taskmgr.exe'])

    const mac = fakeSpawn(new Set(['open']))
    expect(await openSystemMonitor('darwin', mac.spawn)).toEqual({ ok: true })
    expect(systemMonitorCandidates('darwin')[0].args).toEqual(['-a', 'Activity Monitor'])
  })

  it('walks Linux monitors until one is installed', async () => {
    const kde = fakeSpawn(new Set(['plasma-systemmonitor']))
    expect(await openSystemMonitor('linux', kde.spawn)).toEqual({ ok: true })
    expect(kde.calls).toEqual(['gnome-system-monitor', 'plasma-systemmonitor'])
  })

  it('reports failure instead of hanging when nothing is installed', async () => {
    const none = fakeSpawn(new Set())
    const result = await openSystemMonitor('linux', none.spawn)
    expect(result.ok).toBe(false)
    expect(none.calls).toHaveLength(systemMonitorCandidates('linux').length)
    expect(await openSystemMonitor('aix', none.spawn)).toEqual({ ok: false, error: 'unsupported platform' })
  })
})
