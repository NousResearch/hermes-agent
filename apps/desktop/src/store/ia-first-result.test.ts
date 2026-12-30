// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type * as GatewayStore from '@/store/gateway'
import { requestGatewayForAgent } from '@/store/gateway'

import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from './desktop-metrics'
import {
  immediateMetricsLocks,
  setMetricsGate,
  settleMetrics,
  storedMetricsRecords
} from './desktop-metrics-test-locks'
import { $guidanceLedger } from './guidance-ledger'
import { noteSentMessage, observeInstanceReady, resetFirstResultForTests } from './ia-first-result'
import { _resetInboxForTests, type InboxItem, refreshInbox } from './inbox'
import { $onboardingPhase, $setupGuidePhase } from './onboarding-phase'
import { $gatewayState } from './session'
import { $shellChoice } from './shell-variant'
import { noteTaskFinished } from './starter-ideas'

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  requestGatewayForAgent: vi.fn()
}))
vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification: vi.fn() }))

async function recorded(prefix: string): Promise<Record<string, number>> {
  await settleMetrics()

  return Object.fromEntries(
    storedMetricsRecords()
      .flatMap(record => Object.entries(record.today?.actions ?? {}))
      .filter(([key]) => key.startsWith(prefix))
  )
}

let stop: () => void = () => undefined

beforeEach(() => {
  immediateMetricsLocks()
  window.localStorage.clear()
  resetDesktopMetricsForTests()
  resetFirstResultForTests()
  $apiRequestScope.set({ connectionId: 'gateway', profile: 'default' })
  bindDesktopMetrics(null, 'gateway|default')
  $shellChoice.set(true)
  // A new install's verdict: a newcomer with nothing finished yet.
  $guidanceLedger.set({ renameSplash: 'not_applicable' })
  $gatewayState.set('idle')
  $onboardingPhase.set('idle')
  $setupGuidePhase.set('shown')
})

afterEach(() => {
  stop()
  resetDesktopMetricsForTests()
  vi.unstubAllGlobals()
})

describe('a newcomer’s first result', () => {
  it('counts instance ready once the window can run, then the first message and finished task once each', async () => {
    stop = observeInstanceReady()
    $gatewayState.set('open')
    // Connected, but setup is on screen, and the consent answer is read after the connection opens.
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    expect(await recorded('ia.first_result.')).toEqual({})

    $setupGuidePhase.set('done')
    $gatewayState.set('connecting')
    $gatewayState.set('open')

    noteSentMessage('sessions')
    noteSentMessage('sessions')
    noteTaskFinished('chat-a')
    noteTaskFinished('chat-a')
    noteTaskFinished('chat-b')

    expect(await recorded('ia.first_result.')).toEqual({
      'ia.first_result.instance_ready|state': 1,
      'ia.first_result.message|state': 1,
      'ia.first_result.task_finished|state': 1
    })
  })

  it('counts instance ready when the consent answer is the last thing to arrive', async () => {
    $setupGuidePhase.set('done')
    $gatewayState.set('open')
    stop = observeInstanceReady()
    await setMetricsGate(captureDesktopMetricsGate, 'on')

    expect(await recorded('ia.first_result.')).toEqual({ 'ia.first_result.instance_ready|state': 1 })
  })

  it('is not a first for someone who used Hermes before, or once a task has finished', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    $guidanceLedger.set({ renameSplash: 'seen' })
    $setupGuidePhase.set('done')
    $gatewayState.set('open')
    stop = observeInstanceReady()
    noteSentMessage('sessions')

    $guidanceLedger.set({ finishedTaskChats: ['chat-a'], renameSplash: 'not_applicable' })
    noteSentMessage('sessions')

    expect(await recorded('ia.first_result.')).toEqual({})
  })

  it('records nothing while consent is off, and does not replay it when consent turns on later', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'off')
    $setupGuidePhase.set('done')
    $gatewayState.set('open')
    stop = observeInstanceReady()
    noteSentMessage('sessions')
    noteTaskFinished('chat-a')
    expect(await recorded('ia.')).toEqual({})

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    noteTaskFinished('chat-b')

    // The firsts happened while off: a later instance-ready or second finished task is not one.
    expect(await recorded('ia.first_result.')).toEqual({})
  })

  it('does not count a first that passed while off once consent turns on before any task finished', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'off')
    $setupGuidePhase.set('done')
    $gatewayState.set('open')
    stop = observeInstanceReady()
    noteSentMessage('sessions')

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    $gatewayState.set('connecting')
    $gatewayState.set('open')
    noteSentMessage('sessions')

    expect(await recorded('ia.first_result.')).toEqual({})
  })
})

const run = (id: string, over: Partial<InboxItem> = {}): InboxItem => ({
  delivered_at: 1_700_000_000,
  job_id: 'job-private',
  job_name: 'Private routine',
  preview: 'private result',
  running: false,
  session_id: id,
  unread: true,
  ...over
})

async function listInbox(items: InboxItem[]) {
  vi.mocked(requestGatewayForAgent).mockResolvedValueOnce({ items, unread_count: items.length })
  await refreshInbox()
}

describe('the first proactive result', () => {
  beforeEach(() => _resetInboxForTests())

  it('counts the first routine result to land in an Inbox that had none, once', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    await listInbox([run('run-a', { running: true })])
    await listInbox([run('run-a')])
    await listInbox([run('run-b'), run('run-a')])

    expect(await recorded('ia.first_result.')).toEqual({ 'ia.first_result.proactive|state': 1 })
    expect(JSON.stringify(storedMetricsRecords())).not.toMatch(/private/i)
  })

  it('is not a first when the Inbox already held results', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    await listInbox([run('run-a')])
    await listInbox([run('run-b'), run('run-a')])

    expect(await recorded('ia.first_result.')).toEqual({})
  })

  it('records nothing while consent is off', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'off')
    await listInbox([])
    await listInbox([run('run-a')])

    expect(await recorded('ia.')).toEqual({})
  })
})
