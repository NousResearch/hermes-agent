// @vitest-environment jsdom
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import { parseUiPreferencesWrite, readUiPreferences, writeUiPreferences } from '../../../electron/ui-preferences'

const dirs: string[] = []
const HIDDEN = 'hermes.desktop.hiddenSidebarAgents.v1'
const MACHINES = 'hermes.desktop.portalSidebar.machineOrder.v1'
const AGENTS = 'hermes.desktop.portalSidebar.agentOrderByMachine.v1'
const SHOW_IGNORED = 'hermes.desktop.files.showIgnored'
const tick = (ms = 400) => new Promise(resolve => setTimeout(resolve, ms))

afterEach(() => {
  window.localStorage.clear()
  window.sessionStorage.clear()

  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

/** One page load of an origin holding `stored`, against the machine store file, as boot.ts + main.tsx run it. */
async function load(
  file: string,
  stored: Record<string, string> = {},
  { full = false, late = false } = {}
) {
  window.localStorage.clear()
  window.sessionStorage.clear()
  Object.entries(stored).forEach(([key, value]) => window.localStorage.setItem(key, value))
  vi.resetModules()
  const sync = await import('./sync')
  sync.captureOwnPreferences()
  sync.hydrateFromSnapshot(late ? null : readUiPreferences(file))
  const prefs = await import('@/store/agent-sidebar-preferences')
  const order = await import('@/store/portal-agent-order')

  const stop = sync.startUiPreferencesSync({
    read: async () => readUiPreferences(file),
    write: async payload => {
      if (full) {
        throw new Error('preferences store is full')
      }

      return writeUiPreferences(file, parseUiPreferencesWrite(payload))
    }
  })

  return { order, prefs, stop }
}

it('an agent hidden from the chat list in one browser stays hidden in another', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-agents-'))
  dirs.push(dir)
  const file = path.join(dir, 'ui-preferences.json')
  const duplicate = { connectionId: 'workstation', profile: 'bear' }

  const first = await load(file)
  await tick()
  first.prefs.setSidebarAgentHidden(duplicate, true)
  await tick()
  first.stop()

  // A phone, or the same Webapp on another origin: its own empty localStorage.
  const second = await load(file)
  await tick()
  second.stop()

  expect(second.prefs.$hiddenSidebarAgents.get()).toContain(second.prefs.agentSidebarKey(duplicate))
})

/** What a browser that joined the store before the hidden list was shared holds. */
async function joinedBeforeSharing(file: string, own: Record<string, string>) {
  const { generation = '' } = await writeUiPreferences(file, {
    values: { 'hermes.desktop.sessionListDensity': 'compact' }
  })

  return { ...own, 'hermes:ui-preferences:generation': generation }
}

function storedHere(): Record<string, string> {
  const keys = Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index) ?? '')

  return Object.fromEntries(keys.map(key => [key, window.localStorage.getItem(key) ?? '']))
}

it('a browser that already shared its preferences keeps the agents it had hidden, and shares them', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-agents-'))
  dirs.push(dir)
  const file = path.join(dir, 'ui-preferences.json')
  const list = JSON.stringify(['["workstation","bear"]'])
  const laptop = await joinedBeforeSharing(file, { [SHOW_IGNORED]: 'true', [HIDDEN]: list })
  const phone = await joinedBeforeSharing(file, {})

  // The browser with nothing hidden updates first.
  const first = await load(file, phone)
  await tick()
  first.stop()
  const phoneAfter = storedHere()

  // Its first read came after the app loaded, so nothing was cleared before the import.
  const second = await load(file, laptop, { late: true })
  expect(second.prefs.$hiddenSidebarAgents.get()).toEqual(['["workstation","bear"]'])
  await tick()
  second.stop()
  expect(window.localStorage.getItem(HIDDEN)).toBe(list)
  expect(readUiPreferences(file).values[HIDDEN]).toBe(list)
  // A key shared all along and missing from the store was reset by a peer: it is not offered again.
  expect(readUiPreferences(file).values).not.toHaveProperty([SHOW_IGNORED])

  const third = await load(file, phoneAfter)
  await tick()
  third.stop()
  expect(third.prefs.$hiddenSidebarAgents.get()).toEqual(['["workstation","bear"]'])
})

it('an agent shown again in one browser does not come back hidden from another', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-agents-'))
  dirs.push(dir)
  const file = path.join(dir, 'ui-preferences.json')
  const agent = { connectionId: 'workstation', profile: 'bear' }
  const laptop = await joinedBeforeSharing(file, { [HIDDEN]: JSON.stringify(['["workstation","bear"]']) })

  const first = await load(file, laptop)
  expect(first.prefs.$hiddenSidebarAgents.get()).toHaveLength(1)
  await tick()
  first.stop()
  const laptopAfter = storedHere()
  expect(laptopAfter).toHaveProperty([HIDDEN])

  const second = await load(file)
  await tick()
  second.prefs.setSidebarAgentHidden(agent, false)
  await tick()
  second.stop()

  const third = await load(file, laptopAfter)
  await tick()
  third.stop()
  expect(third.prefs.$hiddenSidebarAgents.get()).toEqual([])
  expect(readUiPreferences(file).values[HIDDEN]).toBe('[]')
})

it('showing the last agent hidden here keeps the one another browser hid meanwhile', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-agents-'))
  dirs.push(dir)
  const file = path.join(dir, 'ui-preferences.json')
  const bear = '["workstation","bear"]'
  const fox = '["workstation","fox"]'
  await writeUiPreferences(file, { values: { [HIDDEN]: JSON.stringify([bear]) } })

  const here = await load(file)
  await tick()
  // The other browser's change is in the store, and this one has not polled it yet.
  await writeUiPreferences(file, { values: { [HIDDEN]: JSON.stringify([bear, fox]) } })
  here.prefs.setSidebarAgentHidden({ connectionId: 'workstation', profile: 'bear' }, false)
  await tick()
  here.stop()

  expect(JSON.parse(readUiPreferences(file).values[HIDDEN] ?? 'null')).toEqual([fox])
  expect(here.prefs.$hiddenSidebarAgents.get()).toEqual([fox])
})

it('a store with no room for the list does not cost this browser its hidden agents', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-agents-'))
  dirs.push(dir)
  const file = path.join(dir, 'ui-preferences.json')
  const list = JSON.stringify(['["workstation","bear"]'])

  const here = await load(file, await joinedBeforeSharing(file, { [HIDDEN]: list }), { full: true })
  await tick()
  here.stop()

  expect(here.prefs.$hiddenSidebarAgents.get()).toHaveLength(1)
  expect(window.localStorage.getItem(HIDDEN)).toBe(list)
})

it('the order of machines, agents, chats, projects and sections made in one browser shows in another', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-agents-'))
  dirs.push(dir)
  const file = path.join(dir, 'ui-preferences.json')

  const first = await load(file)
  await tick()
  first.order.persistMachineOrder(['local', 'studio'], ['studio', 'local'])
  first.order.persistAgentOrder('local', ['ada', 'bo'], ['bo', 'ada'])
  first.order.persistProjectOrder('ada', ['p1', 'p2'], ['p2', 'p1'])
  first.order.persistSectionOrder(['home', 'work'], ['work', 'home'])
  first.prefs.setAgentChatOrder({ connectionId: null, profile: 'ada' }, { at: 1, ids: ['c2', 'c1'] })
  await tick()
  first.stop()

  const second = await load(file)
  await tick()
  second.stop()

  expect(second.order.$portalMachineOrder.get()).toEqual(['studio', 'local'])
  expect(second.order.$portalAgentOrderByMachine.get()).toEqual({ local: ['bo', 'ada'] })
  expect(second.order.$portalProjectOrderByAgent.get()).toEqual({ ada: ['p2', 'p1'] })
  expect(second.order.$portalSectionOrder.get()).toEqual(['work', 'home'])
  expect(second.prefs.$portalAgentChatOrder.get()).toEqual({ '[null,"ada"]': { at: 1, ids: ['c2', 'c1'] } })
})

it('an order made before it was shared is kept and reaches the browsers that had none', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-agents-'))
  dirs.push(dir)
  const file = path.join(dir, 'ui-preferences.json')
  const agents = JSON.stringify({ local: ['bo', 'ada'] })
  const machines = JSON.stringify(['studio', 'local'])
  const laptop = await joinedBeforeSharing(file, { [AGENTS]: agents, [MACHINES]: machines })
  const phone = await joinedBeforeSharing(file, {})

  // The browser without an order of its own updates first.
  const first = await load(file, phone)
  await tick()
  first.stop()
  const phoneAfter = storedHere()

  const second = await load(file, laptop)
  await tick()
  second.stop()
  expect(second.order.$portalAgentOrderByMachine.get()).toEqual({ local: ['bo', 'ada'] })
  expect(readUiPreferences(file).values).toMatchObject({ [AGENTS]: agents, [MACHINES]: machines })

  const third = await load(file, phoneAfter)
  await tick()
  third.stop()
  expect(third.order.$portalMachineOrder.get()).toEqual(['studio', 'local'])
  expect(third.order.$portalAgentOrderByMachine.get()).toEqual({ local: ['bo', 'ada'] })
})
