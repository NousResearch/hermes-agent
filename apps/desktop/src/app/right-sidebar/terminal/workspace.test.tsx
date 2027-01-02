import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { $backgroundStatusBySession } from '@/store/composer-status'
import { $shellChoice } from '@/store/shell-variant'
import { reactRoot } from '@/test/react-root'

import { $terminalTakeover } from '../store'

import { seedAgentTerminalCommand, syncAgentTerminalSnapshot } from './agent-terminal-stream'
import { installManualFrames } from './manual-frames.test-helper'
import { $activeTerminalId, $terminals, ensureAgentTerminal } from './terminals'
import { TerminalWorkspace } from './workspace'

vi.mock('@/store/composer-status', async () => ({
  $backgroundStatusBySession: (await import('nanostores')).atom({})
}))
vi.mock('./agent-terminal-stream', () => ({ seedAgentTerminalCommand: vi.fn(), syncAgentTerminalSnapshot: vi.fn() }))
vi.mock('./buffer', () => ({ setActiveTerminalId: vi.fn() }))
vi.mock('./terminals', async () => {
  const { atom } = await import('nanostores')

  return { $activeTerminalId: atom<string | null>(null), $terminals: atom([]), ensureAgentTerminal: vi.fn() }
})
vi.mock('./instance', () => ({
  AgentTerminalInstance: ({ id }: { id: string }) => <div data-terminal={id} />,
  TerminalInstance: ({ id }: { id: string }) => <div data-terminal={id} />
}))

const mount = reactRoot()
let frames: ReturnType<typeof installManualFrames>

function runFrame() {
  expect(frames.pending()).toBe(1)
  act(() => frames.flush())
}

function ids() {
  return Array.from(mount.container!.querySelectorAll('[data-terminal]'), node => node.getAttribute('data-terminal'))
}

const terminalZone = (options?: Parameters<typeof group>[1]) =>
  group(['terminal'], { active: 'terminal', id: 'terminal-zone', ...options })

describe('TerminalWorkspace deferred siblings', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    $terminalTakeover.set(false)
    $shellChoice.set(true)
    $layoutTree.set(terminalZone())
    $backgroundStatusBySession.set({})
    ;(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    frames = installManualFrames()
    $terminals.set([
      { id: 'shell', kind: 'user', title: 'Shell', auto: true, cwd: '' },
      { id: 'agent', kind: 'agent', title: 'Agent', auto: true, cwd: '', procId: 'proc' }
    ])
    $activeTerminalId.set('shell')
  })

  afterEach(() => {
    mount.unmount()
    $terminalTakeover.set(false)
    $shellChoice.set(null)
    $layoutTree.set(null)
    $backgroundStatusBySession.set({})
    vi.unstubAllGlobals()
  })

  it('mounts the active terminal first and siblings only after a paint opportunity', () => {
    mount.render(<TerminalWorkspace onAddSelectionToChat={() => undefined} />)
    expect(ids()).toEqual(['shell'])
    const shell = mount.container!.querySelector('[data-terminal="shell"]')
    expect(frames.pending()).toBe(1)
    runFrame()
    expect(ids()).toEqual(['shell'])
    runFrame()
    expect(ids()).toEqual(['shell', 'agent'])
    expect(mount.container!.querySelector('[data-terminal="shell"]')).toBe(shell)
    expect(frames.pending()).toBe(0)
  })

  it('keeps mounted terminals when selection changes before the deferred frame', () => {
    mount.render(<TerminalWorkspace onAddSelectionToChat={() => undefined} />)
    const shell = mount.container!.querySelector('[data-terminal="shell"]')
    act(() => $activeTerminalId.set('agent'))
    expect(ids()).toEqual(['shell', 'agent'])
    const agent = mount.container!.querySelector('[data-terminal="agent"]')
    act(() => $activeTerminalId.set('shell'))
    expect(mount.container!.querySelector('[data-terminal="shell"]')).toBe(shell)
    expect(mount.container!.querySelector('[data-terminal="agent"]')).toBe(agent)
  })

  it('surfaces agent background processes only while the terminal pane is on screen', () => {
    act(() => $layoutTree.set(terminalZone({ active: 'terminal', id: 'terminal-zone', minimized: true })))
    mount.render(<TerminalWorkspace onAddSelectionToChat={() => undefined} />)
    act(() => {
      $backgroundStatusBySession.set({
        session: [{ id: 'proc-1', title: 'serve --port 3000' }]
      } as never)
    })
    expect(ensureAgentTerminal).not.toHaveBeenCalled()

    act(() => $layoutTree.set(terminalZone()))
    expect(ensureAgentTerminal).toHaveBeenCalledWith('proc-1', 'serve --port 3000')
  })

  it('ignores the takeover flag while a sibling tab owns the stack', () => {
    act(() => {
      $terminalTakeover.set(true)
      $layoutTree.set(group(['workspace', 'terminal'], { active: 'workspace', id: 'shared-zone' }))
    })
    mount.render(<TerminalWorkspace onAddSelectionToChat={() => undefined} />)
    act(() => {
      $backgroundStatusBySession.set({
        session: [{ id: 'proc-1', title: 'serve --port 3000' }]
      } as never)
    })
    expect(ensureAgentTerminal).not.toHaveBeenCalled()

    act(() => $layoutTree.set(group(['workspace', 'terminal'], { active: 'terminal', id: 'shared-zone' })))
    expect(ensureAgentTerminal).toHaveBeenCalledWith('proc-1', 'serve --port 3000')
  })

  it('ignores the takeover flag while the terminal zone is minimized', () => {
    act(() => {
      $terminalTakeover.set(true)
      $layoutTree.set(terminalZone({ active: 'terminal', id: 'terminal-zone', minimized: true }))
    })
    mount.render(<TerminalWorkspace onAddSelectionToChat={() => undefined} />)
    act(() => {
      $backgroundStatusBySession.set({
        session: [{ id: 'proc-1', title: 'serve --port 3000' }]
      } as never)
    })
    expect(ensureAgentTerminal).not.toHaveBeenCalled()

    act(() => $layoutTree.set(terminalZone()))
    expect(ensureAgentTerminal).toHaveBeenCalledWith('proc-1', 'serve --port 3000')
  })

  it('keeps seeding and snapshot sync for every listed process while hidden', () => {
    act(() => $layoutTree.set(terminalZone({ active: 'terminal', id: 'terminal-zone', minimized: true })))
    mount.render(<TerminalWorkspace onAddSelectionToChat={() => undefined} />)
    act(() => {
      $backgroundStatusBySession.set({
        session: [{ id: 'proc-1', output: 'done', title: 'serve --port 3000' }]
      } as never)
    })
    expect(ensureAgentTerminal).not.toHaveBeenCalled()
    expect(seedAgentTerminalCommand).toHaveBeenCalledWith('proc-1', 'serve --port 3000')
    expect(syncAgentTerminalSnapshot).toHaveBeenCalledWith('proc-1', 'done')
  })

  it('cancels the pending frame on unmount', () => {
    mount.render(<TerminalWorkspace onAddSelectionToChat={() => undefined} />)
    runFrame()
    expect(frames.pending()).toBe(1)
    mount.unmount()
    expect(frames.pending()).toBe(0)
  })
})
