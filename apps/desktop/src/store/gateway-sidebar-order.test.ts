// @vitest-environment jsdom
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesApiRequest } from '@/global'

import { parseUiPreferencesWrite, readUiPreferences, writeUiPreferences } from '../../electron/ui-preferences'

import { $connectionsRegistry } from './connection-registry-state'
import { $followGatewayOrder, startGatewaySidebarOrder } from './gateway-sidebar-order'
import { $portalAgentOrderByMachine, $portalProjectOrderByAgent, $portalSectionOrder } from './portal-agent-order'

const AGENTS = 'hermes.desktop.portalSidebar.agentOrderByMachine.v1'
const PROJECTS = 'hermes.desktop.portalSidebar.projectOrderByAgent.v1'
const SECTIONS = 'hermes.desktop.portalSidebar.sectionOrder.v1'
const BASE = 'hermes.desktop.portalSidebar.gatewayOrderBase.v1'

const here = (...profiles: string[]) => profiles.map(profile => JSON.stringify(['studio', profile]))
const there = (...profiles: string[]) => profiles.map(profile => JSON.stringify([null, profile]))

let dir = ''
let file = ''
let stop = () => {}
let refuseWrites = false
let account: string | undefined = 'owner'
let api = vi.fn<(request: HermesApiRequest) => Promise<unknown>>()

const remote = (key: string) => JSON.parse(readUiPreferences(file).values[key] ?? 'null') as unknown
const store = (values: Record<string, unknown>) =>
  writeUiPreferences(file, {
    values: Object.fromEntries(Object.entries(values).map(([key, value]) => [key, JSON.stringify(value)]))
  })

/** One round: the focus event asks at once, as returning to the window does. */
async function round() {
  window.dispatchEvent(new Event('focus'))
  await new Promise(resolve => setTimeout(resolve, 450))
}

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-gateway-order-'))
  file = path.join(dir, 'ui-preferences.json')
  refuseWrites = false
  account = 'owner'

  api = vi.fn(async ({ body, connectionId, method }: HermesApiRequest) => {
    if (connectionId !== 'studio') {
      throw new Error('404: Not Found')
    }

    if (method !== 'PATCH') {
      return { ...readUiPreferences(file), orderAccount: account }
    }

    if (refuseWrites) {
      throw new Error('503: busy')
    }

    return writeUiPreferences(file, parseUiPreferencesWrite(body))
  })

  Object.assign(window, { hermesDesktop: { api } })
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'Laptop' },
      { id: 'box', kind: 'ssh', label: 'Box' },
      { id: 'old', kind: 'remote', label: 'Old' },
      { id: 'studio', kind: 'remote', label: 'Studio' }
    ]
  } as DesktopConnectionsRegistry)
  $followGatewayOrder.set(true)
})

afterEach(() => {
  $followGatewayOrder.set(false)
  stop()
  $connectionsRegistry.set(null)
  $portalAgentOrderByMachine.set({})
  $portalProjectOrderByAgent.set({})
  $portalSectionOrder.set([])
  window.localStorage.clear()
  Reflect.deleteProperty(window, 'hermesDesktop')
  fs.rmSync(dir, { force: true, recursive: true })
})

it('an order made here is stored on the machine under its own names, and its other entries stay', async () => {
  await store({ [AGENTS]: { elsewhere: ['x'] } })
  $portalAgentOrderByMachine.set({ local: there('me'), studio: here('bo', 'ada') })
  $portalProjectOrderByAgent.set({ [here('ada')[0]!]: ['p2', 'p1'], [there('me')[0]!]: ['mine'] })
  $portalSectionOrder.set(['work', 'home'])
  stop = startGatewaySidebarOrder()
  await round()

  expect(remote(AGENTS)).toEqual({ elsewhere: ['x'], local: there('bo', 'ada') })
  expect(remote(PROJECTS)).toEqual({ [there('ada')[0]!]: ['p2', 'p1'] })
  expect(remote(SECTIONS)).toEqual(['work', 'home'])
})

it('on first contact the order already on the machine counts; this computer keeps its own agents', async () => {
  await store({ [AGENTS]: { local: there('bo', 'ada') }, [SECTIONS]: ['work', 'home'] })
  $portalAgentOrderByMachine.set({ local: there('me', 'you'), studio: here('ada', 'bo') })
  stop = startGatewaySidebarOrder()
  await round()

  expect($portalAgentOrderByMachine.get()).toEqual({ local: there('me', 'you'), studio: here('bo', 'ada') })
  expect($portalSectionOrder.get()).toEqual(['work', 'home'])
})

it('switched off and on again, the order on the machine counts once more', async () => {
  $portalAgentOrderByMachine.set({ studio: here('ada', 'bo') })
  stop = startGatewaySidebarOrder()
  await round()
  $followGatewayOrder.set(false)
  await store({ [AGENTS]: { local: there('ada', 'bo', 'cy') } })
  $portalAgentOrderByMachine.set({ studio: here('bo', 'ada') })
  await round()
  expect(remote(AGENTS)).toEqual({ local: there('ada', 'bo', 'cy') })

  $followGatewayOrder.set(true)
  await round()
  expect($portalAgentOrderByMachine.get().studio).toEqual(here('ada', 'bo', 'cy'))
})

it('then the side that changed wins, and changes on both sides are merged', async () => {
  $portalAgentOrderByMachine.set({ studio: here('ada', 'bo', 'cy') })
  stop = startGatewaySidebarOrder()
  await round()

  await store({ [AGENTS]: { local: there('cy', 'ada', 'bo') } })
  await round()
  expect($portalAgentOrderByMachine.get().studio).toEqual(here('cy', 'ada', 'bo'))

  $portalAgentOrderByMachine.set({ studio: here('bo', 'cy', 'ada') })
  await round()
  expect(remote(AGENTS)).toEqual({ local: there('bo', 'cy', 'ada') })

  // Moved here while a new agent was placed there.
  await store({ [AGENTS]: { local: there('bo', 'cy', 'ada', 'di') } })
  $portalAgentOrderByMachine.set({ studio: here('ada', 'bo', 'cy') })
  await round()
  expect($portalAgentOrderByMachine.get().studio).toEqual(here('ada', 'bo', 'cy', 'di'))
  expect(remote(AGENTS)).toEqual({ local: there('ada', 'bo', 'cy', 'di') })
})

it('a change the machine could not take is sent again, not undone', async () => {
  $portalAgentOrderByMachine.set({ studio: here('ada', 'bo') })
  stop = startGatewaySidebarOrder()
  await round()

  refuseWrites = true
  $portalAgentOrderByMachine.set({ studio: here('bo', 'ada') })
  await round()
  expect($portalAgentOrderByMachine.get().studio).toEqual(here('bo', 'ada'))

  refuseWrites = false
  await round()
  expect(remote(AGENTS)).toEqual({ local: there('bo', 'ada') })
})

it('a machine whose store was replaced gets the order back', async () => {
  $portalAgentOrderByMachine.set({ studio: here('bo', 'ada') })
  stop = startGatewaySidebarOrder()
  await round()

  fs.rmSync(file)
  await round()
  expect($portalAgentOrderByMachine.get().studio).toEqual(here('bo', 'ada'))
  expect(remote(AGENTS)).toEqual({ local: there('bo', 'ada') })
})

it('asks no machine while the switch is off, and never the local or an SSH one', async () => {
  $followGatewayOrder.set(false)
  stop = startGatewaySidebarOrder()
  await round()
  expect(api).not.toHaveBeenCalled()

  $followGatewayOrder.set(true)
  await round()
  expect(new Set(api.mock.calls.map(([request]) => request.connectionId))).toEqual(new Set(['old', 'studio']))
  expect(api.mock.calls.every(([request]) => request.passive)).toBe(true)
  expect(JSON.parse(window.localStorage.getItem(BASE) ?? '{}')).not.toHaveProperty('old')
})

it('leaves a machine alone that keeps one order for all its accounts', async () => {
  account = undefined
  await store({ [AGENTS]: { local: there('ada', 'bo') } })
  $portalAgentOrderByMachine.set({ studio: here('bo', 'ada') })
  stop = startGatewaySidebarOrder()
  await round()

  expect($portalAgentOrderByMachine.get().studio).toEqual(here('bo', 'ada'))
  expect(remote(AGENTS)).toEqual({ local: there('ada', 'bo') })
})

it('connected with another account, the first one\'s order is not passed on', async () => {
  $portalAgentOrderByMachine.set({ local: there('me'), studio: here('bo', 'ada') })
  $portalProjectOrderByAgent.set({ [here('ada')[0]!]: ['p2', 'p1'] })
  $portalSectionOrder.set(['work', 'home'])
  stop = startGatewaySidebarOrder()
  await round()

  // The same machine, now showing the other account its own, still empty order.
  fs.rmSync(file)
  account = 'other'
  await round()
  await round()
  expect($portalAgentOrderByMachine.get()).toEqual({ local: there('me') })
  expect($portalProjectOrderByAgent.get()).toEqual({})
  expect([remote(AGENTS), remote(PROJECTS)]).toEqual([null, null])
})

it('is quiet once both sides agree', async () => {
  $portalAgentOrderByMachine.set({ studio: here('bo', 'ada') })
  stop = startGatewaySidebarOrder()
  await round()
  const { revision } = readUiPreferences(file)
  await round()
  await round()
  expect(readUiPreferences(file).revision).toBe(revision)
})
