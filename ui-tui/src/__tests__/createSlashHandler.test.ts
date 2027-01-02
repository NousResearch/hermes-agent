import { JsonRpcGatewayError } from '@hermes/shared/json-rpc-channel'
import { TUI_SESSION_MODEL_FLAG } from '@hermes/shared/slash-input'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import SLASH_EXEC from '../../../apps/shared/src/slash-exec-verdicts.json' with { type: 'json' }
import { createSlashHandler } from '../app/createSlashHandler.js'
import type { SelectionApi, SlashHandlerContext } from '../app/interfaces.js'
import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { findSlashCommand } from '../app/slash/registry.js'
import { tuiOffersSlashCommand } from '../app/slashOffer.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import type * as EnvModule from '../config/env.js'
import { toTranscriptMessages } from '../domain/messages.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { QueueItem } from '../hooks/useQueue.js'
import { applyLocale, resetLocale, t } from '../i18n/runtime.js'
import * as ClipboardModule from '../lib/clipboard.js'
import * as Osc52Module from '../lib/osc52.js'
import * as TerminalSetupModule from '../lib/terminalSetup.js'
import { defineWidgetApp, removeWidgetApp } from '../sdk/registry.js'
import type { Msg, SlashCatalog } from '../types.js'

// DASHBOARD_TUI_MODE resolves once at module load from HERMES_TUI_DASHBOARD,
// so toggling process.env in a test body can't move it. Mock just that one
// export (everything else stays real) and flip the holder per test.
const envState = { dashboardTuiMode: false }
vi.mock('../config/env.js', async importActual => {
  const actual = await importActual<typeof EnvModule>()

  return {
    ...actual,
    get DASHBOARD_TUI_MODE() {
      return envState.dashboardTuiMode
    }
  }
})

describe('createSlashHandler', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    resetOverlayState()
    resetUiState()
    envState.dashboardTuiMode = false
  })

  it('does not execute a stale fallback command after switching destinations', async () => {
    patchUiState({ sid: 'owner' })
    const ctx = buildCtx()
    let reject!: (error: unknown) => void
    const slashExec = new Promise((_, fail) => { reject = fail })
    ctx.gateway.gw.request.mockImplementation((method: string) =>
      method === 'slash.exec' ? slashExec : Promise.resolve({})
    )
    createSlashHandler(ctx)('/unknown-command')
    patchUiState({ sid: 'other' })
    reject(new Error('worker failed'))
    await new Promise(resolve => setImmediate(resolve))
    expect(gatewayWork(ctx)).toHaveLength(1)
  })

  it('gives back images /loop did not use, and starts the loop on a gateway that refuses them', async () => {
    patchUiState({ sid: 'owner' })
    const ctx = buildCtx()
    ctx.gateway.gw.isCanonical = true
    const attachments = [{ mime: 'image/png', path: '/staged/shot.png' }]
    const restoreImages = vi.fn()
    const expand = (value: string) => value.replace('[[ Image 1 ]]', '').trim()
    const sent = () => ctx.gateway.gw.request.mock.calls.filter(([method]) => method === 'slash.exec')

    ctx.gateway.gw.request.mockResolvedValue({ attachments_used: false, output: 'Loop stopped' })
    createSlashHandler(ctx)('/loop stop [[ Image 1 ]]', { attachments, expand, restoreImages })
    await vi.waitFor(() => expect(restoreImages).toHaveBeenCalledTimes(1))
    expect(sent()[0]![1]).toMatchObject({ command: 'loop stop' })

    ctx.gateway.gw.request.mockReset()
    ctx.gateway.gw.request.mockImplementation((_method: string, params?: Record<string, unknown>) =>
      params?.attachments
        ? Promise.reject(
            Object.assign(new Error('invalid_params'), { code: 4000, data: { detail: '/loop does not take attachments' } })
          )
        : Promise.resolve({ output: 'Loop set' })
    )
    createSlashHandler(ctx)('/loop 5m compare [[ Image 1 ]]', { attachments, expand, restoreImages })
    await vi.waitFor(() => expect(restoreImages).toHaveBeenCalledTimes(2))
    expect(sent().map(([, params]) => 'attachments' in params!)).toEqual([true, false])
  })

  it('sends /loop its attached images with the command', async () => {
    patchUiState({ sid: 'owner' })
    const ctx = buildCtx()
    ctx.gateway.gw.isCanonical = true
    ctx.gateway.gw.request.mockResolvedValue({ attachments_used: true, output: 'Loop set' })
    const attachments = [{ mime: 'image/png', path: '/staged/shot.png' }]
    createSlashHandler(ctx)('/loop 5m compare', { attachments, expand: value => value })
    await new Promise(resolve => setImmediate(resolve))
    expect(ctx.gateway.gw.request).toHaveBeenCalledWith('slash.exec', {
      attachments,
      command: 'loop 5m compare',
      session_id: 'owner'
    })
    expect(ctx.transcript.sys).not.toHaveBeenCalledWith(expect.stringContaining('not used'))
  })

  it.each(['/undo', '/retry'])('%s keeps a new prompt when the rewind reply arrives late', async command => {
    patchUiState({ sid: 'owner' })
    const ctx = buildCtx()
    const prompt: Msg = { role: 'user', text: 'same' }
    const next = { ...prompt }
    const echo: Msg = { kind: 'slash', role: 'system', text: command }
    const notice: Msg = { role: 'system', text: 'notice' }
    const previous: Msg = { kind: 'trail', role: 'system', text: '', tools: ['earlier'] }
    const rows: Msg[] = [
      previous,
      prompt,
      { kind: 'trail', role: 'system', text: '', thinking: 'reasoning', tools: ['read'] },
      notice,
      { images: ['output.png'], kind: 'image', role: 'system', text: '' },
      { role: 'assistant', text: 'answer' },
      echo
    ]
    ctx.local.getHistoryItems.mockReturnValue(rows)
    ctx.local.getLastUserMsg.mockReturnValue(prompt.text)
    ctx.transcript.trimLastExchange.mockImplementation((items: Msg[]) =>
      items.slice(0, items.findLastIndex(row => row.role === 'user'))
    )
    ctx.gateway.rpc.mockResolvedValue({ removed: 2 })

    createSlashHandler(ctx)(command)
    rows.push(next)
    await new Promise(resolve => setImmediate(resolve))

    const [update] = ctx.transcript.setHistoryItems.mock.calls[0]!
    const kept = update(rows)
    expect(kept).toEqual([previous, notice, echo, next])
    expect(kept.at(-1)).toBe(next)
  })

  it.each(['/undo', '/retry'])('%s removes clarification answers with the prompt but keeps shell output', async command => {
    patchUiState({ sid: 'owner' })
    const ctx = buildCtx()
    const content = JSON.stringify({
      outcome: 'submitted',
      responses: [{ question: 'Where?', status: 'answered', user_response: 'here' }]
    })
    const rows = toTranscriptMessages([
      { role: 'user', text: 'earlier' },
      { role: 'assistant', text: 'kept' },
      { role: 'user', text: '!pwd' }, // Literal prompt, not the shell echo below.
      { content, name: 'clarify', role: 'tool' },
      { role: 'assistant', text: 'done' }
    ])
    const shell: Msg = { role: 'user', text: '!pwd', userSource: 'shell' }
    const output: Msg = { role: 'system', text: '/work' }
    const kept = [...rows.slice(0, 2), shell, output]
    rows.push(shell, output)
    ctx.local.getHistoryItems.mockReturnValue(rows)
    ctx.local.getLastUserMsg.mockReturnValue('!pwd')
    ctx.gateway.rpc.mockResolvedValue({ removed: 4 })

    createSlashHandler(ctx)(command)
    await new Promise(resolve => setImmediate(resolve))

    const [update] = ctx.transcript.setHistoryItems.mock.calls[0]!
    expect(update(rows)).toEqual(kept)
  })

  it('opens the unified sessions overlay for /resume', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/resume')).toBe(true)
    expect(getOverlayState().sessions).toBe(true)
  })

  it('resumes a prior session by id when /resume has an argument', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/resume sid-old')).toBe(true)
    expect(ctx.session.resumeById).toHaveBeenCalledWith('sid-old')
    expect(getOverlayState().sessions).toBe(false)
  })

  it('opens the unified sessions overlay locally even when the current session is busy', () => {
    patchUiState({ busy: true, sid: 'sid-abc' })
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/resume')).toBe(true)
    expect(getOverlayState().sessions).toBe(true)
    expect(ctx.session.guardBusySessionSwitch).not.toHaveBeenCalled()
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('resumes by id while the current session is busy', () => {
    patchUiState({ busy: true, sid: 'sid-abc' })
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/resume sid-old')).toBe(true)
    expect(ctx.session.guardBusySessionSwitch).not.toHaveBeenCalled()
    expect(ctx.session.resumeById).toHaveBeenCalledWith('sid-old')
  })

  it('opens the grid-test overlay locally', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/grid-test 6x4')).toBe(true)
    expect(getOverlayState().widget).toMatchObject({ appId: 'grid-test' })
    expect(getOverlayState().widget?.state).toMatchObject({ cols: 6, nested: false, rows: 4, streams: false })
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('handles /redraw locally without slash worker fallback', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/redraw')).toBe(true)
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('opens the editor locally for /prompt without slash worker fallback', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/prompt')).toBe(true)
    expect(ctx.composer.openEditor).toHaveBeenCalledTimes(1)
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('routes /compose to the editor and seeds inline text', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/compose draft text')).toBe(true)
    expect(ctx.composer.setInput).toHaveBeenCalledWith('draft text')
    expect(ctx.composer.openEditor).toHaveBeenCalledTimes(1)
  })

  it('exits locally for /quit', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/quit')).toBe(true)
    expect(ctx.session.die).toHaveBeenCalledTimes(1)
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('keeps hosted dashboard chat alive for /exit', () => {
    envState.dashboardTuiMode = true
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/exit')).toBe(true)
    expect(ctx.session.die).not.toHaveBeenCalled()
    expect(gatewayWork(ctx)).toEqual([])
    expect(ctx.transcript.sys).toHaveBeenCalledWith(t('slashCmd.core.quit.dashboardDisabled'))
  })

  it('resolves the /exit refusal at run time so a locale swap is observed', () => {
    envState.dashboardTuiMode = true
    const ctx = buildCtx()

    applyLocale('xx', { lang: 'xx', messages: { 'slashCmd.core.quit.dashboardDisabled': 'ZZ' }, surface: 'tui' })

    try {
      expect(createSlashHandler(ctx)('/exit')).toBe(true)
      expect(ctx.transcript.sys).toHaveBeenCalledWith('ZZ')
    } finally {
      resetLocale()
    }
  })

  it('handles /update locally and exits with code 42 via dieWithCode', () => {
    vi.useFakeTimers()
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/update')).toBe(true)
    expect(gatewayWork(ctx)).toEqual([])

    // Advance past the 100ms setTimeout
    vi.advanceTimersByTime(150)
    expect(ctx.session.dieWithCode).toHaveBeenCalledWith(42)

    vi.useRealTimers()
  })

  it('refuses /update in hosted dashboard chat instead of killing the PTY', () => {
    vi.useFakeTimers()
    envState.dashboardTuiMode = true
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/update')).toBe(true)
    expect(ctx.session.dieWithCode).not.toHaveBeenCalled()
    expect(gatewayWork(ctx)).toEqual([])
    expect(ctx.transcript.sys).toHaveBeenCalledWith(t('slashCmd.core.update.dashboardDisabled'))

    vi.advanceTimersByTime(150)
    expect(ctx.session.dieWithCode).not.toHaveBeenCalled()

    vi.useRealTimers()
  })

  it('routes /status to live session.status instead of slash worker', async () => {
    patchUiState({ sid: 'sid-abc' })
    const rpc = vi.fn(() => Promise.resolve({ output: 'Hermes TUI Status' }))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/status')).toBe(true)
    expect(rpc).toHaveBeenCalledWith('session.status', { session_id: 'sid-abc' })
    expect(gatewayWork(ctx)).toEqual([])
    await vi.waitFor(() => {
      expect(ctx.transcript.page).toHaveBeenCalledWith('Hermes TUI Status', t('slashCmd.core.status.pageTitle'))
    })
  })

  it('keeps typed /model switches session-scoped by default', async () => {
    patchUiState({ sid: 'sid-abc' })

    const ctx = buildCtx({
      gateway: {
        ...buildGateway(),
        rpc: vi.fn(() => Promise.resolve({ value: 'x-model' }))
      }
    })

    expect(createSlashHandler(ctx)('/model x-model')).toBe(true)
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.set', {
      confirm_expensive_model: false,
      key: 'model',
      session_id: 'sid-abc',
      value: 'x-model'
    })
  })

  it('opens the model picker with refresh for /model --refresh', () => {
    patchUiState({ sid: 'sid-abc' })
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/model --refresh')).toBe(true)
    expect(getOverlayState().modelPicker).toEqual({ refresh: true })
    expect(ctx.gateway.rpc).not.toHaveBeenCalled()
  })

  it('honors TUI picker session scope without adding --global', async () => {
    patchUiState({ sid: 'sid-abc' })

    const ctx = buildCtx({
      gateway: {
        ...buildGateway(),
        rpc: vi.fn(() => Promise.resolve({ value: 'anthropic/claude-sonnet-4.6' }))
      }
    })

    expect(
      createSlashHandler(ctx)(`/model anthropic/claude-sonnet-4.6 --provider openrouter ${TUI_SESSION_MODEL_FLAG}`)
    ).toBe(true)
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.set', {
      confirm_expensive_model: false,
      key: 'model',
      session_id: 'sid-abc',
      value: 'anthropic/claude-sonnet-4.6 --provider openrouter --session'
    })
  })

  it('does not duplicate --global for explicit persistent model switches', () => {
    patchUiState({ sid: 'sid-abc' })
    const ctx = buildCtx()

    createSlashHandler(ctx)('/model x-model --global')
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.set', {
      confirm_expensive_model: false,
      key: 'model',
      session_id: 'sid-abc',
      value: 'x-model --global'
    })
  })

  it('prefers OSC52 copy for remote sessions', async () => {
    const writeClipboardText = vi.spyOn(ClipboardModule, 'writeClipboardText').mockResolvedValue(true)
    const writeOsc52Clipboard = vi.spyOn(Osc52Module, 'writeOsc52Clipboard').mockReturnValue(true)
    vi.spyOn(TerminalSetupModule, 'isRemoteShellSession').mockReturnValue(true)

    const ctx = buildCtx({
      local: {
        ...buildLocal(),
        getHistoryItems: vi.fn(() => [{ role: 'assistant', text: 'remote answer' }])
      }
    })

    expect(createSlashHandler(ctx)('/copy')).toBe(true)
    await vi.waitFor(() => {
      expect(writeOsc52Clipboard).toHaveBeenCalledWith('remote answer')
    })
    expect(writeClipboardText).not.toHaveBeenCalled()
  })

  it('bare /copy skips interrupt markers and failure cards for the last real answer', async () => {
    const writeClipboardText = vi.spyOn(ClipboardModule, 'writeClipboardText').mockResolvedValue(true)
    vi.spyOn(TerminalSetupModule, 'isRemoteShellSession').mockReturnValue(false)

    const ctx = buildCtx({
      local: {
        ...buildLocal(),
        getHistoryItems: vi.fn(() => [
          { role: 'assistant', text: 'the real answer' },
          { noAnswer: true, role: 'assistant', text: '*[interrupted]*' },
          { noAnswer: true, role: 'assistant', text: 'Provider error: 503' }
        ])
      }
    })

    expect(createSlashHandler(ctx)('/copy')).toBe(true)
    await vi.waitFor(() => {
      expect(writeClipboardText).toHaveBeenCalledWith('the real answer')
    })
  })

  it('keeps native-first copy in local tmux sessions', async () => {
    const tmuxBackup = process.env.TMUX
    process.env.TMUX = '/tmp/tmux-123/default,1,0'

    const writeClipboardText = vi.spyOn(ClipboardModule, 'writeClipboardText').mockResolvedValue(true)
    const writeOsc52Clipboard = vi.spyOn(Osc52Module, 'writeOsc52Clipboard').mockReturnValue(true)
    vi.spyOn(TerminalSetupModule, 'isRemoteShellSession').mockReturnValue(false)

    const ctx = buildCtx({
      local: {
        ...buildLocal(),
        getHistoryItems: vi.fn(() => [{ role: 'assistant', text: 'local answer' }])
      }
    })

    expect(createSlashHandler(ctx)('/copy')).toBe(true)
    await vi.waitFor(() => {
      expect(writeClipboardText).toHaveBeenCalledWith('local answer')
    })
    expect(writeOsc52Clipboard).not.toHaveBeenCalled()

    process.env.TMUX = tmuxBackup
  })

  it('applies /reasoning hide to the thinking section immediately', async () => {
    patchUiState({ sections: { thinking: 'expanded' }, showReasoning: true, sid: 'sid-abc' })

    const ctx = buildCtx({
      gateway: {
        ...buildGateway(),
        rpc: vi.fn(() => Promise.resolve({ value: 'hide' }))
      }
    })

    expect(createSlashHandler(ctx)('/reasoning hide')).toBe(true)

    await vi.waitFor(() => {
      expect(getUiState().showReasoning).toBe(false)
      expect(getUiState().sections.thinking).toBe('hidden')
    })
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.set', {
      key: 'reasoning',
      session_id: 'sid-abc',
      value: 'hide'
    })
  })

  it('applies /reasoning show to the thinking section immediately', async () => {
    patchUiState({ sections: { thinking: 'hidden' }, showReasoning: false, sid: 'sid-abc' })

    const ctx = buildCtx({
      gateway: {
        ...buildGateway(),
        rpc: vi.fn(() => Promise.resolve({ value: 'show' }))
      }
    })

    expect(createSlashHandler(ctx)('/reasoning show')).toBe(true)

    await vi.waitFor(() => {
      expect(getUiState().showReasoning).toBe(true)
      expect(getUiState().sections.thinking).toBe('expanded')
    })
  })

  it('reads /reasoning status for the active session', () => {
    patchUiState({ sid: 'sid-abc' })
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/reasoning')).toBe(true)
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.get', {
      key: 'reasoning',
      session_id: 'sid-abc'
    })
  })

  it.each(['max'])('sends plain /reasoning %s without a scope (session default)', effort => {
    patchUiState({ sid: 'sid-abc' })
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)(`/reasoning ${effort}`)).toBe(true)
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.set', {
      key: 'reasoning',
      session_id: 'sid-abc',
      value: effort
    })
  })

  it('sends /reasoning <level> --global as global config.set', () => {
    patchUiState({ sid: 'sid-abc' })
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/reasoning high --global')).toBe(true)
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.set', {
      key: 'reasoning',
      scope: 'global',
      session_id: 'sid-abc',
      value: 'high'
    })
  })

  it('strips /reasoning session flags before config.set', () => {
    patchUiState({ sid: 'sid-abc' })
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/reasoning low --session')).toBe(true)
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.set', {
      key: 'reasoning',
      scope: 'session',
      session_id: 'sid-abc',
      value: 'low'
    })
  })

  it('opens the skills hub locally for bare /skills', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/skills')).toBe(true)
    expect(getOverlayState().skillsHub).toBe(true)
    expect(ctx.gateway.rpc).not.toHaveBeenCalled()
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('routes /skills install <name> to skills.manage without opening overlay', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/skills install foo')).toBe(true)
    expect(getOverlayState().skillsHub).toBe(false)
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('skills.manage', {
      action: 'install',
      query: 'foo'
    })
  })

  it('shows what /skills install installed: the scan report the gateway returned', async () => {
    const log = 'Fetching: owner/repo/foo\nScan: foo (owner/repo/community)  Verdict: SAFE'
    const rpc = vi.fn(() => Promise.resolve({ installed: true, log, name: 'foo' }))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/skills install foo')).toBe(true)
    await vi.waitFor(() =>
      expect(ctx.transcript.panel).toHaveBeenCalledWith(t('slashCmd.ops.skills.installed', 'foo'), [{ text: log }])
    )
  })

  it('opens the pet picker for /pet list only', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/pet list')).toBe(true)
    expect(getOverlayState().petPicker).toBe(true)
    expect(gatewayWork(ctx)).toEqual([])

    resetOverlayState()
    expect(createSlashHandler(ctx)('/pet')).toBe(true)
    expect(getOverlayState().petPicker).toBe(false)
    expect(ctx.gateway.gw.request).toHaveBeenCalledWith('slash.exec', expect.objectContaining({ command: 'pet' }))

    resetOverlayState()
    expect(createSlashHandler(ctx)('/pet toggle')).toBe(true)
    expect(getOverlayState().petPicker).toBe(false)
    expect(ctx.gateway.gw.request).toHaveBeenCalledWith(
      'slash.exec',
      expect.objectContaining({ command: 'pet toggle' })
    )
  })

  it('routes /skills browse [page] to skills.manage with a numeric page', () => {
    const ctx = buildCtx()

    createSlashHandler(ctx)('/skills browse 3')
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('skills.manage', {
      action: 'browse',
      page: 3
    })
  })

  it('delegates non-native /skills subcommands to slash.exec', () => {
    const ctx = buildCtx()

    createSlashHandler(ctx)('/skills check')
    expect(ctx.gateway.rpc).not.toHaveBeenCalled()
    expect(ctx.gateway.gw.request).toHaveBeenCalledWith('slash.exec', {
      command: 'skills check',
      session_id: null
    })
  })

  it('passes /new <title> through to the session lifecycle', () => {
    const ctx = buildCtx()

    createSlashHandler(ctx)('/new sprint planning')
    getOverlayState().confirm?.onConfirm()

    expect(ctx.session.newSession).toHaveBeenCalledWith(t('slashCmd.core.clear.newSessionStarted'), 'sprint planning')
    expect(ctx.gateway.rpc).not.toHaveBeenCalled()
  })

  it.each([
    ['/new sprint planning', t('slashCmd.core.clear.newSessionStarted'), 'sprint planning'],
    ['/clear', undefined, undefined]
  ])('skips the confirmation for %s when config disables it', (command, message, title) => {
    patchUiState({ destructiveSlashConfirm: false })
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)(command)).toBe(true)

    expect(getOverlayState().confirm).toBeNull()
    expect(ctx.session.newSession).toHaveBeenCalledWith(message, title)
  })

  it('routes the /reset catalog alias through the local fresh-session lifecycle', () => {
    const ctx = buildCtx({
      local: {
        catalog: {
          canon: {
            '/new': '/new',
            '/reset': '/new'
          }
        }
      }
    })

    createSlashHandler(ctx)('/reset')
    getOverlayState().confirm?.onConfirm()

    expect(ctx.session.newSession).toHaveBeenCalledWith(t('slashCmd.core.clear.newSessionStarted'), undefined)
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('hydrates a branch through session resume without prematurely replacing source state', async () => {
    patchUiState({ sid: 'sid-parent' })
    const rpc = vi.fn(() => Promise.resolve({ session_id: 'sid-branch', title: 'branch title' }))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/branch branch title')).toBe(true)

    expect(rpc).toHaveBeenCalledWith('session.branch', { name: 'branch title', session_id: 'sid-parent' })
    await vi.waitFor(() => {
      expect(ctx.session.resumeById).toHaveBeenCalledWith('sid-branch')
      expect(ctx.transcript.sys).toHaveBeenCalledWith('branched → branch title')
    })
    expect(getUiState().sid).toBe('sid-parent')
    expect(ctx.session.closeSession).not.toHaveBeenCalled()
    expect(ctx.transcript.setHistoryItems).not.toHaveBeenCalled()
  })

  it('only applies compression snapshots while execution authority is fresh', async () => {
    const source = {
      model: 'test', tools: {}, skills: {}, execution_epoch: 'owner', execution_generation: 2,
      execution_state: 'idle', running: false, stored_session_id: 'stored-source'
    }

    const flush = () => new Promise(resolve => setImmediate(resolve))

    for (const change of [
      { execution_generation: 3, execution_state: 'running', running: true },
      { execution_epoch: 'replacement', execution_generation: 0 },
      { execution_state: 'complete' },
      { stored_session_id: 'other' }
    ]) {
      patchUiState({ sid: 'source', info: source, busy: false })
      let resolve!: (value: any) => void
      const rpc = vi.fn(() => new Promise<any>(done => { resolve = done }))
      const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })
      createSlashHandler(ctx)('/compress')
      const current = { ...source, ...change }
      patchUiState({ info: current, busy: current.running, usage: { calls: 8, input: 8, output: 8, total: 16 } })
      resolve({ info: source, messages: [{ role: 'assistant', text: 'old summary' }], usage: { total: 1 } })
      await flush()
      expect(getUiState().info).toEqual(current)
      expect(getUiState().usage.total).toBe(16)
      expect(ctx.transcript.setHistoryItems).not.toHaveBeenCalled()
    }

    // Stale/missing snapshot versions cannot erase established authority either.
    for (const info of [undefined, { ...source, execution_generation: 1 }, { ...source, execution_epoch: 'old' }]) {
      patchUiState({ sid: 'source', info: source, busy: false })
      const ctx = buildCtx({ gateway: { ...buildGateway(), rpc: vi.fn(async () => ({ info, messages: [] })) } })
      createSlashHandler(ctx)('/compress')
      await flush()
      expect(getUiState().info).toEqual(source)
      expect(ctx.transcript.setHistoryItems).not.toHaveBeenCalled()
    }

    // Ordinary metadata refresh is not a new execution; fresh partial info merges.
    patchUiState({ sid: 'source', info: source, busy: false })
    let resolve!: (value: any) => void
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc: vi.fn(() => new Promise<any>(done => { resolve = done })) } })
    createSlashHandler(ctx)('/compress')
    patchUiState({ info: { ...source, model: 'refreshed' } })
    resolve({ info: { execution_epoch: 'owner', execution_generation: 2 }, messages: [{ role: 'assistant', text: 'fresh summary' }] })
    await flush()
    expect(getUiState().info).toMatchObject({ ...source, model: 'refreshed' })
    expect(ctx.transcript.setHistoryItems).toHaveBeenCalledWith(expect.arrayContaining([
      expect.objectContaining({ role: 'assistant', text: 'fresh summary' })
    ]))
  })

  it('reloads skills in the live gateway and refreshes the catalog', async () => {
    const rpc = vi.fn((method: string) => {
      if (method === 'skills.reload') {
        return Promise.resolve({ output: '42 skill(s) available' })
      }

      if (method === 'commands.catalog') {
        return Promise.resolve({ canon: { '/new-skill': '/new-skill' }, pairs: [['/new-skill', 'demo']] })
      }

      return Promise.resolve({})
    })

    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    createSlashHandler(ctx)('/reload skills')

    expect(rpc).toHaveBeenCalledWith('skills.reload', {})
    await vi.waitFor(() => {
      expect(ctx.transcript.page).toHaveBeenCalledWith('42 skill(s) available', 'Reload Skills')
      expect(ctx.local.setCatalog).toHaveBeenCalledWith(
        expect.objectContaining({ canon: { '/new-skill': '/new-skill' }, pairs: [['/new-skill', 'demo']] })
      )
    })
    expect(gatewayWork(ctx)).toEqual([])
  })

  // Regressions from Copilot review on #19835: /voice output + frontend
  // binding state must both track the gateway's fresh ``record_key`` on
  // every response, or a config edit shows the new shortcut in text
  // while push-to-talk still fires the old one until the next mtime
  // poll (~5s).
  it('/voice status renders the gateway record_key and pushes it into frontend state', async () => {
    const rpc = vi.fn(() => Promise.resolve({ enabled: true, record_key: 'ctrl+space', tts: false }))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/voice status')).toBe(true)
    await vi.waitFor(() => {
      expect(ctx.transcript.sys).toHaveBeenCalledWith('  Record key: Ctrl+Space')
    })
    expect(ctx.voice.setVoiceRecordKey).toHaveBeenCalledWith(
      expect.objectContaining({ ch: 'space', mod: 'ctrl', named: 'space' })
    )
  })

  it('/voice on renders the configured binding for the start/stop hint', async () => {
    const rpc = vi.fn(() => Promise.resolve({ enabled: true, record_key: 'alt+r', tts: false }))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/voice on')).toBe(true)
    await vi.waitFor(() => {
      expect(ctx.transcript.sys).toHaveBeenCalledWith('  Alt+R to start/stop recording')
    })
    expect(ctx.voice.setVoiceRecordKey).toHaveBeenCalledWith(expect.objectContaining({ ch: 'r', mod: 'alt' }))
  })

  // Round-2 Copilot review on #19835: a response missing ``record_key``
  // (e.g. the old tts branch, or any future branch that forgets to
  // include it) MUST NOT clobber the user's cached binding back to
  // Ctrl+B. The label still renders the default for display; the
  // frontend state keeps whatever was last authoritatively set.
  it('/voice tts without record_key does not clobber cached frontend binding', async () => {
    const rpc = vi.fn(() => Promise.resolve({ enabled: true, tts: true }))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/voice tts')).toBe(true)
    await vi.waitFor(() => {
      expect(ctx.transcript.sys).toHaveBeenCalled()
    })
    expect(ctx.voice.setVoiceRecordKey).not.toHaveBeenCalled()
  })

  it('cycles details mode and persists it', async () => {
    const ctx = buildCtx()

    expect(getUiState().detailsMode).toBe('collapsed')
    expect(createSlashHandler(ctx)('/verbose details toggle')).toBe(true)
    expect(getUiState().detailsMode).toBe('expanded')
    expect(getUiState().detailsModeCommandOverride).toBe(true)
    expect(getUiState().sections).toEqual({
      thinking: 'expanded',
      tools: 'expanded',
      subagents: 'expanded',
      activity: 'expanded'
    })
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.set', {
      key: 'details_mode',
      value: 'expanded'
    })
  })

  it('sets a per-section override and persists it under details_mode.<section>', () => {
    const ctx = buildCtx()

    expect(createSlashHandler(ctx)('/verbose details activity hidden')).toBe(true)
    expect(getUiState().sections.activity).toBe('hidden')
    expect(ctx.gateway.rpc).toHaveBeenCalledWith('config.set', {
      key: 'details_mode.activity',
      value: 'hidden'
    })
  })

  it('clears a per-section override on /verbose details <section> reset', () => {
    const ctx = buildCtx()
    createSlashHandler(ctx)('/verbose details tools expanded')
    expect(getUiState().sections.tools).toBe('expanded')

    createSlashHandler(ctx)('/verbose details tools reset')
    expect(getUiState().sections.tools).toBeUndefined()
    expect(ctx.gateway.rpc).toHaveBeenLastCalledWith('config.set', {
      key: 'details_mode.tools',
      value: ''
    })
  })

  it('rejects unknown section modes', () => {
    const ctx = buildCtx()
    createSlashHandler(ctx)('/verbose details tools blink')
    expect(getUiState().sections.tools).toBeUndefined()
  })

  it.each([
    ['/browser status', 'browser.manage', { action: 'status', session_id: null }],
    ['/browser connect', 'browser.manage', { action: 'connect', session_id: null, url: 'http://127.0.0.1:9222' }],
    ['/reload mcp', 'reload.mcp', { session_id: null }],
    ['/reload', 'reload.env', {}],
    ['/stop', 'process.stop', {}],
    ['/fast status', 'config.get', { key: 'fast', session_id: null }],
    ['/busy status', 'config.get', { key: 'busy' }],
    ['/statusbar indicator', 'config.get', { key: 'indicator' }]
  ])('routes %s through native RPC (no slash worker)', (command, method, params) => {
    const rpc = vi.fn(() => Promise.resolve({}))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)(command)).toBe(true)
    expect(rpc).toHaveBeenCalledWith(method, params)
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('answers the removed /browser use with usage instead of an RPC', () => {
    const rpc = vi.fn(() => Promise.resolve({}))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/browser use off')).toBe(true)
    expect(rpc).not.toHaveBeenCalled()
    expect(ctx.transcript.sys).toHaveBeenCalledWith(expect.stringContaining('/browser [connect|disconnect|status]'))
  })

  it('renders browser connect progress messages from the gateway', async () => {
    const rpc = vi.fn(() =>
      Promise.resolve({
        connected: false,
        messages: [
          "Chromium-family browser isn't running with remote debugging — attempting to launch...",
          'Browser not connected — start a Chromium-family browser with remote debugging and retry /browser connect'
        ],
        url: 'http://127.0.0.1:9222'
      })
    )

    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/browser connect')).toBe(true)
    await vi.waitFor(() => {
      expect(ctx.transcript.sys).toHaveBeenCalledWith(
        "Chromium-family browser isn't running with remote debugging — attempting to launch..."
      )
      expect(ctx.transcript.sys).toHaveBeenCalledWith(
        'Browser not connected — start a Chromium-family browser with remote debugging and retry /browser connect'
      )
      expect(ctx.transcript.sys).not.toHaveBeenCalledWith('browser connect failed')
    })
  })

  it('routes /rollback through native RPC when a session is active', () => {
    patchUiState({ sid: 'sid-abc' })
    const rpc = vi.fn(() => Promise.resolve({}))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/rollback')).toBe(true)
    expect(rpc).toHaveBeenCalledWith('rollback.list', { session_id: 'sid-abc' })
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('hot-swaps the live indicator when /statusbar indicator <style> succeeds', async () => {
    const rpc = vi.fn(() => Promise.resolve({ value: 'emoji' }))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/statusbar indicator emoji')).toBe(true)
    expect(rpc).toHaveBeenCalledWith('config.set', { key: 'indicator', value: 'emoji' })
    await vi.waitFor(() => expect(getUiState().indicatorStyle).toBe('emoji'))
  })

  it('rejects unknown indicator styles before hitting the gateway', () => {
    const rpc = vi.fn(() => Promise.resolve({}))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/statusbar indicator sparkle')).toBe(true)
    expect(rpc).not.toHaveBeenCalled()
  })

  it('drops stale slash.exec output after a newer slash', async () => {
    let resolveLate: (v: { output?: string }) => void
    let slashExecCalls = 0

    const ctx = buildCtx({
      gateway: {
        gw: {
          getLogTail: vi.fn(() => ''),
          request: vi.fn((method: string) => {
            if (method === 'slash.exec') {
              slashExecCalls += 1

              if (slashExecCalls === 1) {
                return new Promise<{ output?: string }>(res => {
                  resolveLate = res
                })
              }

              return Promise.resolve({ output: 'fresh' })
            }

            return Promise.resolve({})
          })
        },
        rpc: vi.fn(() => Promise.resolve({}))
      }
    })

    const h = createSlashHandler(ctx)
    expect(h('/slow')).toBe(true)
    expect(h('/later')).toBe(true)
    resolveLate!({ output: 'too late' })
    await vi.waitFor(() => {
      expect(ctx.transcript.sys).toHaveBeenCalled()
    })

    expect(ctx.transcript.sys).not.toHaveBeenCalledWith('too late')
  })

  it('dispatches command.dispatch with typed alias', async () => {
    const ctx = buildCtx({
      gateway: {
        gw: {
          getLogTail: vi.fn(() => ''),
          request: vi.fn((method: string) => {
            if (method === 'slash.exec') {
              return Promise.reject(new Error('no'))
            }

            if (method === 'command.dispatch') {
              return Promise.resolve({ type: 'alias', target: 'help' })
            }

            return Promise.resolve({})
          })
        },
        rpc: vi.fn(() => Promise.resolve({}))
      }
    })

    const h = createSlashHandler(ctx)
    expect(h('/zzz')).toBe(true)
    await vi.waitFor(() => {
      expect(ctx.transcript.panel).toHaveBeenCalledWith(expect.any(String), expect.any(Array))
    })
  })

  it('resolves unique local aliases through the catalog', () => {
    const ctx = buildCtx({
      local: {
        catalog: {
          canon: {
            '/h': '/help',
            '/help': '/help'
          }
        }
      }
    })

    expect(createSlashHandler(ctx)('/h')).toBe(true)
    expect(ctx.transcript.panel).toHaveBeenCalledWith(expect.any(String), expect.any(Array))
  })

  it('lets exact catalog commands win over longer prefix matches', async () => {
    const ctx = buildCtx({
      local: {
        catalog: {
          canon: {
            '/profile': '/profile',
            '/plugins': '/plugins'
          }
        }
      }
    })

    expect(createSlashHandler(ctx)('/profile')).toBe(true)
    await vi.waitFor(() => {
      expect(ctx.gateway.gw.request).toHaveBeenCalledWith('slash.exec', {
        command: 'profile',
        session_id: null
      })
    })
    expect(ctx.transcript.sys).not.toHaveBeenCalledWith(expect.stringContaining('ambiguous command'))
  })

  it.each(['/platform', '/Snap', '/set_home'])('answers the retired %s with its notice and runs nothing', command => {
    const rpc = vi.fn(() => Promise.resolve({}))

    const ctx = buildCtx({
      gateway: { ...buildGateway(), rpc },
      local: {
        catalog: {
          canon: { '/backup': '/backup', '/platforms': '/platforms', '/sethome': '/sethome', '/snapshot-x': '/snapshot-x' },
          retired: {
            '/platform': '`/platform` is now `/platforms`.',
            '/set-home': '`/set-home` is now `/sethome`.',
            '/snap': '`/snap` is now `/backup snapshot`.'
          }
        }
      }
    })

    expect(createSlashHandler(ctx)(`${command} arg`)).toBe(true)
    expect(ctx.transcript.sys).toHaveBeenCalledTimes(1)
    expect(ctx.transcript.sys).toHaveBeenCalledWith(expect.stringMatching(/is now `\/(platforms|backup snapshot|sethome)`/))
    expect(gatewayWork(ctx)).toEqual([])
    expect(rpc).not.toHaveBeenCalled()
  })

  it('retired folded names answer their notice and run nothing; the umbrella forms still run', async () => {
    const rpc = vi.fn(() => Promise.resolve({ value: 'on' }))
    const retired = { '/battery': '`/battery` is now `/statusbar battery`.' }
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc }, local: { catalog: { canon: {}, retired } } as any })
    const slash = createSlashHandler(ctx)

    // Ink's own /details /density answer locally, with or without a backend catalog.
    for (const [command, notice] of [
      ['/details expanded', '`/details` is now `/verbose details`.'],
      ['/detail tools hidden', '`/detail` is now `/verbose details`.'],
      ['/density on', '`/density` is now `/verbose density`.'],
      ['/battery on', retired['/battery']]
    ]) {
      vi.mocked(ctx.transcript.sys).mockClear()
      expect(slash(command!)).toBe(true)
      expect(ctx.transcript.sys).toHaveBeenCalledTimes(1)
      expect(ctx.transcript.sys).toHaveBeenCalledWith(notice)
    }

    expect(createSlashHandler(buildCtx())('/density')).toBe(true)
    expect(rpc).not.toHaveBeenCalled()
    expect(gatewayWork(ctx)).toEqual([])
    expect(getUiState()).toMatchObject({ battery: false, compact: false, detailsMode: 'collapsed', sections: {} })

    slash('/statusbar battery on')
    slash('/verbose details expanded')
    await vi.waitFor(() => expect(getUiState()).toMatchObject({ battery: true, detailsMode: 'expanded' }))
    expect(rpc).toHaveBeenCalledWith('config.set', { key: 'battery', value: 'on' })
    expect(rpc).toHaveBeenCalledWith('config.set', { key: 'details_mode', value: 'expanded' })
  })

  it.each(['/platform', '/snapshot'])('answers the retired %s before a user widget of the same name', command => {
    const id = command.slice(1)
    const init = vi.fn(() => ({}))
    defineWidgetApp({ help: 'user widget', id, init, reduce: state => state, render: () => null })

    try {
      const ctx = buildCtx({
        local: {
          catalog: {
            canon: { '/backup': '/backup', '/platforms': '/platforms' },
            retired: {
              '/platform': '`/platform` is now `/platforms`.',
              '/snapshot': '`/snapshot` is now `/backup snapshot`.'
            }
          }
        }
      })

      expect(createSlashHandler(ctx)(command)).toBe(true)
      expect(ctx.transcript.sys).toHaveBeenCalledTimes(1)
      expect(ctx.transcript.sys).toHaveBeenCalledWith(expect.stringMatching(/is now `\/(platforms|backup snapshot)`/))
      expect(init).not.toHaveBeenCalled()
      expect(gatewayWork(ctx)).toEqual([])
    } finally {
      removeWidgetApp(id)
    }
  })

  it('treats _ and - as the same character in command names', () => {
    const rpc = vi.fn(() => Promise.resolve({}))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    expect(createSlashHandler(ctx)('/replay_diff')).toBe(true)
    expect(ctx.transcript.sys).toHaveBeenCalledWith(expect.stringContaining('/replay-diff <a> <b>'))
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('matches a catalog command spelled with _ when typed with -', async () => {
    const ctx = buildCtx({ local: { catalog: { canon: { '/my_tool': '/my_tool', '/my-toolbox': '/my-toolbox' } } } })

    expect(createSlashHandler(ctx)('/my-tool x')).toBe(true)
    await vi.waitFor(() => {
      expect(ctx.gateway.gw.request).toHaveBeenCalledWith('slash.exec', { command: 'my_tool x', session_id: null })
    })
    expect(ctx.transcript.sys).not.toHaveBeenCalledWith(expect.stringContaining('ambiguous command'))
  })

  it.each(['/foo_bar', '/foo-bar'])('runs %s as registered when both separator spellings are', async typed => {
    const ctx = buildCtx({ local: { catalog: { canon: { '/foo-bar': '/foo-bar', '/foo_bar': '/foo_bar' } } } })

    expect(createSlashHandler(ctx)(`${typed} x`)).toBe(true)
    await vi.waitFor(() => {
      expect(gatewayWork(ctx)).toEqual([['slash.exec', { command: `${typed.slice(1)} x`, session_id: null }]])
    })
  })

  it('runs a case-different spelling as the quick command it folds to exactly, not its separator sibling', async () => {
    const ctx = buildCtx({ local: { catalog: { canon: { '/report-now': '/report-now', '/report_now': '/report_now' } } } })

    expect(createSlashHandler(ctx)('/Report_Now x')).toBe(true)
    await vi.waitFor(() => {
      expect(gatewayWork(ctx)).toEqual([['slash.exec', { command: 'report_now x', session_id: null }]])
    })
  })

  it('keeps ambiguous prefix handling when there is no exact catalog match', () => {
    const ctx = buildCtx({
      local: {
        catalog: {
          canon: {
            '/status': '/status',
            '/statusbar': '/statusbar'
          }
        }
      }
    })

    expect(createSlashHandler(ctx)('/stat')).toBe(true)
    expect(ctx.transcript.sys).toHaveBeenCalledWith(expect.stringMatching(/\/status\b.*\/statusbar/))
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('falls through to command.dispatch for skill commands, sending the body but showing the invocation', async () => {
    const skillMessage =
      '[IMPORTANT: The user has invoked the "hermes-agent-dev" skill, indicating they want you to follow its instructions.\n' +
      'The full skill content is loaded below.]\n\nUse this skill to do X.\n\n## Steps\n1. First step'

    const ctx = buildCtx({
      gateway: {
        gw: {
          getLogTail: vi.fn(() => ''),
          request: vi.fn((method: string) => {
            if (method === 'slash.exec') {
              return Promise.reject(new Error('skill command: use command.dispatch'))
            }

            if (method === 'command.dispatch') {
              return Promise.resolve({
                type: 'skill',
                message: skillMessage,
                name: 'hermes-agent-dev',
                display: '/hermes-agent-dev'
              })
            }

            return Promise.resolve({})
          })
        },
        rpc: vi.fn(() => Promise.resolve({}))
      }
    })

    const h = createSlashHandler(ctx)
    expect(h('/hermes-agent-dev')).toBe(true)
    await vi.waitFor(() => {
      expect(ctx.transcript.send).toHaveBeenCalledWith(skillMessage, true, '/hermes-agent-dev')
    })

    // The expanded skill body is model-facing: no transcript line may carry it.
    for (const [line] of ctx.transcript.sys.mock.calls) {
      expect(line).not.toContain('Use this skill to do X')
    }
  })

  it('surfaces the slash worker failure itself instead of the command.dispatch refusal', async () => {
    patchUiState({ sid: 'sid-abc' })

    const ctx = buildCtx({
      gateway: {
        gw: {
          getLogTail: vi.fn(() => ''),
          request: vi.fn((method: string) => {
            if (method === 'slash.exec') {
              return Promise.reject(new JsonRpcGatewayError('slash worker timed out', { code: 5030 }))
            }

            return Promise.reject(
              new JsonRpcGatewayError('not a quick/plugin/bundle/skill command: insights', { code: 4018 })
            )
          })
        },
        rpc: vi.fn(() => Promise.resolve({}))
      }
    })

    expect(createSlashHandler(ctx)('/insights')).toBe(true)
    await vi.waitFor(() => expect(ctx.transcript.sys).toHaveBeenCalled())

    expect(ctx.gateway.gw.request).not.toHaveBeenCalledWith('command.dispatch', expect.anything())
    const line = String(ctx.transcript.sys.mock.calls.at(-1)?.[0])
    expect(line).toContain('/insights')
    expect(line).toMatch(/timed out/)
    expect(line).not.toMatch(/quick\/plugin\/bundle\/skill/)
  })

  it('still falls back to command.dispatch on a 4018 "not mine" refusal', async () => {
    patchUiState({ sid: 'sid-abc' })

    const ctx = buildCtx({
      gateway: {
        gw: {
          getLogTail: vi.fn(() => ''),
          request: vi.fn((method: string) =>
            method === 'slash.exec'
              ? Promise.reject(new JsonRpcGatewayError('skill command: use command.dispatch for /x', { code: 4018 }))
              : Promise.resolve({ type: 'alias', target: 'help' })
          )
        },
        rpc: vi.fn(() => Promise.resolve({}))
      }
    })

    createSlashHandler(ctx)('/x')
    await vi.waitFor(() => expect(ctx.gateway.gw.request).toHaveBeenCalledWith('command.dispatch', expect.anything()))
  })

  const restoreRefusal = (spelling: string) =>
    `snapshot restore mutates live config/state; use command.dispatch for ${spelling}`

  // A gateway that answers slash.exec with `refusal`. command.dispatch succeeds, as a quick command
  // overriding the name would, so a retry shows up as "override ran".
  const refusingCtx = (refusal: Error) => {
    patchUiState({ sid: 'sid-abc' })

    return buildCtx({
      gateway: {
        gw: {
          request: vi.fn((method: string) =>
            method === 'slash.exec'
              ? Promise.reject(refusal)
              : Promise.resolve(method === 'command.dispatch' ? { output: 'override ran', type: 'exec' } : {})
          )
        }
      }
    })
  }

  it('shows the restore guidance slash.exec returns as one system line, not a page', async () => {
    // tui_gateway/methods_tools.py::_cmd_snapshot
    const output =
      '/backup snapshot restore is blocked in the TUI because it changes config/state on disk ' +
      'while the live agent has cached settings. Run it in the classic CLI, then restart the TUI.'

    patchUiState({ sid: 'sid-abc' })
    const ctx = buildCtx({ gateway: { gw: { request: vi.fn(() => Promise.resolve({ output, type: 'exec' })) } } })

    expect(createSlashHandler(ctx)('/backup snapshot restore latest')).toBe(true)
    await vi.waitFor(() => expect(ctx.transcript.sys.mock.calls).toEqual([[output]]))
    expect(ctx.transcript.page).not.toHaveBeenCalled()
    expect(gatewayWork(ctx).map(([method]) => method)).toEqual(['slash.exec'])
  })

  it.each([
    ['/backup snapshot restore latest', '/backup snapshot restore'],
    ['/BACKUP  Snapshot  REWIND', '/backup snapshot restore'],
    ['/snapshot restore latest', '/snapshot restore'],
    ['/snap rewind', '/snapshot restore']
  ])('shows an older gateway\'s refusal of %s as guidance and never dispatches it', async (typed, spelling) => {
    const ctx = refusingCtx(new JsonRpcGatewayError(restoreRefusal(spelling), { code: 4018 }))

    expect(createSlashHandler(ctx)(typed)).toBe(true)
    await vi.waitFor(() => expect(ctx.transcript.sys).toHaveBeenCalled())
    await new Promise(resolve => setImmediate(resolve))

    expect(ctx.transcript.sys.mock.calls).toEqual([[t('userMessages.rpc.snapshotRestoreBlocked', spelling)]])
    expect(ctx.transcript.page).not.toHaveBeenCalled()
    expect(ctx.transcript.send).not.toHaveBeenCalled()
    expect(ctx.gateway.rpc).not.toHaveBeenCalled()
    expect(gatewayWork(ctx)).toEqual([['slash.exec', { command: typed.slice(1), session_id: 'sid-abc' }]])
  })

  it.each([
    // A /plan quick command that already ran and failed with the very same text.
    ['/plan', restoreRefusal('/backup snapshot restore'), 4018],
    ['/plan snapshot restore latest', restoreRefusal('/backup snapshot restore'), 4018],
    ['/plan restore', restoreRefusal('/snapshot restore'), 4018],
    // Not a restore, the other spelling's refusal, a near miss, another code, no code.
    ['/backup snapshot list', restoreRefusal('/backup snapshot restore'), 4018],
    ['/backup snapshot restored', restoreRefusal('/backup snapshot restore'), 4018],
    ['/backup snapshot restore', restoreRefusal('/snapshot restore'), 4018],
    ['/backup snapshot restore', `${restoreRefusal('/backup snapshot restore')}: boom`, 4018],
    ['/backup snapshot restore', `bundle failed: ${restoreRefusal('/backup snapshot restore')}`, 4018],
    ['/backup snapshot restore', restoreRefusal('/backup snapshot restore'), 5030],
    ['/backup snapshot restore', restoreRefusal('/backup snapshot restore'), undefined]
  ])('shows %s failing with a restore refusal as its own error, once: %s (%s)', async (typed, raw, code) => {
    const ctx = refusingCtx(code === undefined ? new Error(raw) : new JsonRpcGatewayError(raw, { code }))

    expect(createSlashHandler(ctx)(typed)).toBe(true)
    await vi.waitFor(() => expect(ctx.transcript.sys).toHaveBeenCalled())
    await new Promise(resolve => setImmediate(resolve))

    expect(ctx.transcript.sys.mock.calls).toEqual([[expect.stringMatching(/^error: /)]])
    expect(gatewayWork(ctx).map(([method]) => method)).toEqual(['slash.exec'])
  })

  it('pages a long owner read from slash.exec like main\'s sidecar output', async () => {
    // The shared owner answers a read as `{type: 'exec', output}` (gateway/session_commands.py);
    // main's sidecar sent bare `{output}`, paged when long. /context and /cron must still open
    // the pager, not collapse to a one-line system row.
    patchUiState({ sid: 'sid-abc' })
    const output = ['Conversation: 4 messages', '  user: 2, assistant: 2, tool: 0, system: 0', 'Model: fake-model'].join('\n')

    const ctx = buildCtx({
      gateway: {
        gw: {
          getLogTail: vi.fn(() => ''),
          request: vi.fn((method: string) =>
            Promise.resolve(method === 'slash.exec' ? { output, type: 'exec' } : {})
          )
        },
        rpc: vi.fn(() => Promise.resolve({}))
      }
    })

    expect(createSlashHandler(ctx)('/context')).toBe(true)
    await vi.waitFor(() => expect(ctx.transcript.page).toHaveBeenCalledWith(output, 'Context'))
    expect(ctx.transcript.sys).not.toHaveBeenCalledWith(output)
  })

  it('keeps a short owner read from slash.exec as a system line', async () => {
    patchUiState({ sid: 'sid-abc' })

    const ctx = buildCtx({
      gateway: {
        gw: {
          getLogTail: vi.fn(() => ''),
          request: vi.fn((method: string) =>
            Promise.resolve(method === 'slash.exec' ? { output: 'Hermes v1', type: 'exec' } : {})
          )
        },
        rpc: vi.fn(() => Promise.resolve({}))
      }
    })

    expect(createSlashHandler(ctx)('/version')).toBe(true)
    await vi.waitFor(() => expect(ctx.transcript.sys).toHaveBeenCalledWith('Hermes v1'))
    expect(ctx.transcript.page).not.toHaveBeenCalled()
  })

  it('handles command.dispatch payloads returned directly by slash.exec', async () => {
    patchUiState({ sid: 'sid-abc' })

    const ctx = buildCtx({
      gateway: {
        gw: {
          getLogTail: vi.fn(() => ''),
          request: vi.fn((method: string) => {
            if (method === 'slash.exec') {
              return Promise.resolve({
                message: 'complete all the steps and provide a final report',
                notice: '⊙ Goal set (20-turn budget): complete all the steps and provide a final report',
                type: 'send'
              })
            }

            return Promise.resolve({})
          })
        },
        rpc: vi.fn(() => Promise.resolve({}))
      }
    })

    const h = createSlashHandler(ctx)
    expect(h('/goal complete all the steps and provide a final report')).toBe(true)

    await vi.waitFor(() => {
      expect(ctx.transcript.sys).toHaveBeenCalledWith(
        '⊙ Goal set (20-turn budget): complete all the steps and provide a final report'
      )
    })
    expect(ctx.transcript.send).toHaveBeenCalledWith('complete all the steps and provide a final report')
    expect(ctx.transcript.sys).not.toHaveBeenCalledWith('/goal: no output')
    expect(ctx.gateway.gw.request).not.toHaveBeenCalledWith('command.dispatch', expect.anything())
  })

  it('/history pages the current TUI transcript (user + assistant)', () => {
    const ctx = buildCtx({
      local: {
        ...buildLocal(),
        getHistoryItems: vi.fn(() => [
          { role: 'user', text: 'hello' },
          { role: 'system', text: 'ignore me' },
          { role: 'assistant', text: 'hi there' },
          { role: 'user', text: 'test' }
        ])
      }
    })

    createSlashHandler(ctx)('/history')
    expect(ctx.transcript.page).toHaveBeenCalledTimes(1)

    const [body] = ctx.transcript.page.mock.calls[0]!

    expect(body).toContain('hello')
    expect(body).toContain('hi there')
    expect(body).toContain('test')
    expect(body).not.toContain('ignore me')
    expect(gatewayWork(ctx)).toEqual([])
  })

  it('/history reports empty state without paging', () => {
    const ctx = buildCtx()

    createSlashHandler(ctx)('/history')
    expect(ctx.transcript.page).not.toHaveBeenCalled()
    expect(ctx.transcript.sys).toHaveBeenCalled()
  })

  it('/save forwards to session.save RPC and reports the returned file', async () => {
    patchUiState({ sid: 'sid-abc' })

    const rpc = vi.fn(() => Promise.resolve({ file: '/tmp/hermes_conversation_test.json' }))

    const ctx = buildCtx({
      gateway: { ...buildGateway(), rpc },
      local: {
        ...buildLocal(),
        getHistoryItems: vi.fn(() => [
          { role: 'system', text: 'intro' },
          { role: 'user', text: 'hello' },
          { role: 'assistant', text: 'hi there' }
        ])
      }
    })

    createSlashHandler(ctx)('/save')

    expect(gatewayWork(ctx)).toEqual([])
    expect(rpc).toHaveBeenCalledWith('session.save', { session_id: 'sid-abc' })

    await vi.waitFor(() => {
      expect(ctx.transcript.sys).toHaveBeenCalledWith(expect.stringContaining('/tmp/hermes_conversation_test.json'))
    })
  })

  it.each(['md notes.md redact', 'json --redact', 'json out.json', 'html'])(
    '/save %s on a gateway without session.export refuses instead of writing raw JSON on its host',
    arg => {
      patchUiState({ sid: 'sid-abc' })

      const rpc = vi.fn(() => Promise.resolve({ file: '/gateway/host/hermes_conversation.json' }))

      const ctx = buildCtx({
        gateway: { ...buildGateway(), rpc },
        local: { ...buildLocal(), getHistoryItems: vi.fn(() => [{ role: 'user', text: 'hello' }]) }
      })

      createSlashHandler(ctx)(`/save ${arg}`)

      expect(rpc).not.toHaveBeenCalled()
      expect(ctx.transcript.sys).toHaveBeenCalledWith(expect.stringContaining('not saved'))
    }
  )

  it.each(['', 'JSON', 'snapshot'])(
    '/save %s on a gateway without session.export still saves raw JSON on its host and says so',
    async arg => {
      patchUiState({ sid: 'sid-abc' })

      const file = '/gateway/host/hermes_conversation.json'
      const rpc = vi.fn(() => Promise.resolve({ file }))

      const ctx = buildCtx({
        gateway: { ...buildGateway(), rpc },
        local: { ...buildLocal(), getHistoryItems: vi.fn(() => [{ role: 'user', text: 'hello' }]) }
      })

      createSlashHandler(ctx)(`/save ${arg}`.trim())

      expect(rpc).toHaveBeenCalledWith('session.save', { session_id: 'sid-abc' })
      await vi.waitFor(() => {
        expect(ctx.transcript.sys).toHaveBeenCalledWith(t('slashCmd.core.save.savedOnHost', file))
      })
    }
  )

  it('/save reports empty state without calling the RPC or slash worker', () => {
    const rpc = vi.fn(() => Promise.resolve({}))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    createSlashHandler(ctx)('/save')

    expect(gatewayWork(ctx)).toEqual([])
    expect(rpc).not.toHaveBeenCalled()
    expect(ctx.transcript.sys).toHaveBeenCalled()
  })

  it('/save without an active session tells the user instead of hitting the RPC', () => {
    // sid stays null (default) but there IS visible conversation
    const rpc = vi.fn(() => Promise.resolve({}))

    const ctx = buildCtx({
      gateway: { ...buildGateway(), rpc },
      local: {
        ...buildLocal(),
        getHistoryItems: vi.fn(() => [{ role: 'user', text: 'hello' }])
      }
    })

    createSlashHandler(ctx)('/save')

    expect(rpc).not.toHaveBeenCalled()
    expect(ctx.transcript.sys).toHaveBeenCalled()
  })

  it('/rollback without an active session tells the user instead of hitting the RPC', () => {
    const rpc = vi.fn(() => Promise.resolve({}))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    createSlashHandler(ctx)('/rollback')

    expect(rpc).not.toHaveBeenCalled()
    expect(ctx.transcript.sys).toHaveBeenCalled()
  })

  // A pasted PR thread / diff / log reaches a skill command as its argument.
  // parseSlashCommand used to split the whole line on `\s+` and rejoin with a
  // single space, so every line break was gone before the skill ran — and the
  // fallback command.dispatch carried that flattened text.
  it('carries a multi-line argument to the backend without flattening it', async () => {
    patchUiState({ sid: 'sid-abc' })

    const arg = 'line one\nline two\n\n  indented tail'

    const ctx = buildCtx({
      gateway: {
        gw: {
          getLogTail: vi.fn(() => ''),
          kill: vi.fn(),
          request: vi.fn((method: string) =>
            method === 'slash.exec' ? Promise.reject(new Error('skill command')) : Promise.resolve({})
          )
        },
        rpc: vi.fn(() => Promise.resolve({}))
      }
    })

    createSlashHandler(ctx)(`/pr-triage ${arg}`)

    expect(ctx.gateway.gw.request).toHaveBeenCalledWith('slash.exec', {
      command: `pr-triage ${arg}`,
      session_id: 'sid-abc'
    })
    await vi.waitFor(() => {
      expect(ctx.gateway.gw.request).toHaveBeenCalledWith('command.dispatch', {
        arg,
        name: 'pr-triage',
        session_id: 'sid-abc'
      })
    })
  })

  it('/title <name> uses session.title RPC and bypasses slash.exec', async () => {
    patchUiState({ sid: 'sid-abc' })
    const rpc = vi.fn(() => Promise.resolve({ pending: false, title: 'my title' }))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    createSlashHandler(ctx)('/title my title')

    expect(rpc).toHaveBeenCalledWith('session.title', { session_id: 'sid-abc', title: 'my title' })
    expect(gatewayWork(ctx)).toEqual([])
    await vi.waitFor(() => {
      expect(ctx.transcript.sys).toHaveBeenCalledWith(expect.stringContaining('my title'))
    })
  })

  it('/title with no args fetches and displays the current title', async () => {
    patchUiState({ sid: 'sid-abc' })
    const rpc = vi.fn(() => Promise.resolve({ title: 'demo title' }))
    const ctx = buildCtx({ gateway: { ...buildGateway(), rpc } })

    createSlashHandler(ctx)('/title')

    expect(rpc).toHaveBeenCalledWith('session.title', { session_id: 'sid-abc' })
    expect(gatewayWork(ctx)).toEqual([])
    await vi.waitFor(() => {
      expect(ctx.transcript.sys).toHaveBeenCalledWith(expect.stringContaining('demo title'))
    })
  })

  // The owner's truth for every registry name and alias (scripts/dump_slash_exec_verdicts.py): a
  // command Ink offers and forwards to slash.exec must be one the owner runs; one it offers because
  // Ink handles it must not forward the bare form anyway (bare /pet did, and was refused).
  it('runs every registry command it offers on the shared gateway', async () => {
    const catalog = {
      canon: {},
      categories: [],
      commands: Object.fromEntries(Object.entries(SLASH_EXEC).map(([name, runs]) => [name, { slash_exec: runs }])),
      pairs: [],
      skillCount: 0,
      sub: {}
    }

    const refused: string[] = []

    for (const [command, ownerRuns] of Object.entries(SLASH_EXEC)) {
      if (ownerRuns || !tuiOffersSlashCommand(command, catalog, findSlashCommand)) {
        continue
      }

      resetUiState()
      patchUiState({ sid: 'sid-offer' })

      const gw = { ...buildGateway().gw, isCanonical: true }
      const ctx = buildCtx({ gateway: { ...buildGateway(), gw }, local: { ...buildLocal(), catalog } })

      // The mock context lacks a few UI-only hooks (`/image` attaches through the composer): such a
      // handler stops in the client and forwards nothing, which is what this checks.
      try {
        createSlashHandler(ctx)(command)
      } catch {
        continue
      }

      await new Promise(resolve => setTimeout(resolve, 0))

      const forwarded = gatewayWork(ctx).some(
        ([method, params]) =>
          (method === 'slash.exec' || method === 'command.dispatch') &&
          `/${String((params as { command?: string; name?: string }).command ?? (params as { name?: string }).name ?? '')}`
            .split(/\s+/)[0] === command
      )

      if (forwarded) {
        refused.push(command)
      }
    }

    expect(refused).toEqual([])
  })

  // A registry name the catalog leaves out of its palette (messaging-only `/platform`, `/pause`) is a
  // real command: the owner gets it as typed (it runs it or says where it runs), never a
  // prefix-expansion into a different command (`/platform list` ran `/platforms list`).
  it('sends an exact registry name as typed instead of prefix-expanding it', () => {
    patchUiState({ sid: 'sid-exact' })

    const ctx = buildCtx({
      local: {
        ...buildLocal(),
        catalog: {
          canon: { '/approvals': '/approvals', '/platforms': '/platforms' },
          categories: [],
          commands: {
            '/approve': { slash_exec: true },
            '/pause': { slash_exec: false },
            '/platform': { slash_exec: false },
            '/platforms': {}
          },
          pairs: [],
          skillCount: 0,
          sub: {}
        }
      }
    })

    const handler = createSlashHandler(ctx)
    handler('/approve session')
    handler('/pause')
    handler('/platform list')

    const sent = gatewayWork(ctx).map(([, params]) => (params as { command?: string }).command)
    expect(sent).toEqual(['approve session', 'pause', 'platform list'])
  })

  it('lists only the commands this TUI runs in /help on the shared gateway', () => {
    const catalog = {
      canon: {},
      categories: [
        {
          name: 'Session',
          pairs: [
            ['/handoff', 'Hand off this session'],
            ['/status', 'Show session info'],
            ['/clear', 'Clear screen'],
            ['/my-skill', 'A skill']
          ] as [string, string][]
        }
      ],
      commands: { '/clear': { slash_exec: false }, '/handoff': { slash_exec: false }, '/status': { slash_exec: true } },
      pairs: [],
      skillCount: 0,
      sub: {}
    }

    const ctx = buildCtx({
      gateway: { ...buildGateway(), gw: { ...buildGateway().gw, isCanonical: true } },
      local: { ...buildLocal(), catalog }
    })

    createSlashHandler(ctx)('/help')

    const sections = vi.mocked(ctx.transcript.panel).mock.calls[0]![1] as {
      rows?: [string, string][]
      title?: string
    }[]

    // /clear is Ink's own; /handoff is the classic CLI's and the owner refuses it.
    expect(sections.find(s => s.title === 'Session')?.rows?.map(([c]) => c)).toEqual(['/status', '/clear', '/my-skill'])
  })
})

const buildCatalog = (overrides: Partial<SlashCatalog>): SlashCatalog => ({
  canon: {},
  categories: [],
  pairs: [],
  skillCount: 0,
  sub: {},
  ...overrides
})

interface GatewayOverride {
  gw?: {
    getLogTail?: () => string
    isCanonical?: boolean
    kill?: (reason?: string) => void
    request?: (method: string, params?: Record<string, unknown>, timeoutMs?: number) => Promise<unknown>
  }
  rpc?: (method: string, params?: Record<string, unknown>) => Promise<Record<string, unknown> | null>
}

interface CtxOverrides {
  composer?: Partial<ReturnType<typeof buildComposer>>
  gateway?: GatewayOverride
  local?: Omit<Partial<ReturnType<typeof buildLocal>>, 'catalog'> & {
    catalog?: null | Partial<SlashCatalog>
  }
  session?: Partial<ReturnType<typeof buildSession>>
  slashFlightRef?: { current: number }
  transcript?: Partial<ReturnType<typeof buildTranscript>>
  voice?: Partial<ReturnType<typeof buildVoice>>
}

const buildCtx = (overrides: CtxOverrides = {}): Ctx => {
  const defaultGateway = buildGateway()
  const defaultLocal = buildLocal()
  const catalog: null | SlashCatalog =
    overrides.local && 'catalog' in overrides.local
      ? overrides.local.catalog
        ? buildCatalog(overrides.local.catalog)
        : null
      : defaultLocal.catalog

  return {
    slashFlightRef: overrides.slashFlightRef ?? { current: 0 },
    composer: { ...buildComposer(), ...overrides.composer },
    gateway: {
      gw: { ...defaultGateway.gw, ...overrides.gateway?.gw } as ReturnType<typeof buildGateway>['gw'],
      rpc: (overrides.gateway?.rpc ?? defaultGateway.rpc) as ReturnType<typeof buildGateway>['rpc']
    },
    local: {
      ...defaultLocal,
      ...overrides.local,
      catalog
    },
    session: { ...buildSession(), ...overrides.session },
    transcript: { ...buildTranscript(), ...overrides.transcript },
    voice: { ...buildVoice(), ...overrides.voice }
  }
}

const buildComposer = () => ({
  appendPaste: vi.fn(async () => {}),
  submitAfterPaste: vi.fn(),
  appendText: vi.fn(),
  attachClipboardImage: vi.fn(),
  attachImagePath: vi.fn(),
  attachImagePaths: vi.fn(async () => {}),
  enqueue: vi.fn(),
  hasSelection: false,
  openEditor: vi.fn(async () => {}),
  paste: vi.fn(),
  queueRef: { current: [] as QueueItem[] },
  selection: {
    captureScrolledRows: vi.fn(),
    clearSelection: vi.fn(),
    copySelection: vi.fn(async () => ''),
    copySelectionNoClear: vi.fn(async () => ''),
    getState: vi.fn(() => null),
    shiftAnchor: vi.fn(),
    shiftSelection: vi.fn(),
    version: vi.fn(() => 0)
  } satisfies SelectionApi,
  setInput: vi.fn()
})

// Gateway traffic other than the fire-and-forget shared_metrics.slash_command every typed command reports.
const gatewayWork = (ctx: { gateway: { gw: { request: unknown } } }) =>
  vi
    .mocked(ctx.gateway.gw.request as (method: string, params?: Record<string, unknown>) => Promise<unknown>)
    .mock.calls.filter(([method]) => method !== 'shared_metrics.slash_command')

const buildGateway = () => ({
  gw: {
    getLogTail: vi.fn(() => ''),
    isCanonical: false,
    kill: vi.fn(),
    request: vi.fn(async (_method: string, _params?: Record<string, unknown>): Promise<unknown> => ({}))
  } as unknown as GatewayClient & {
    getLogTail: ReturnType<typeof vi.fn<() => string>>
    isCanonical: boolean
    kill: ReturnType<typeof vi.fn>
    request: ReturnType<typeof vi.fn<(method: string, params?: Record<string, unknown>) => Promise<unknown>>>
  },
  rpc: vi.fn(async (_method: string, _params?: Record<string, unknown>): Promise<null | Record<string, unknown>> => ({})) as unknown as SlashHandlerContext['gateway']['rpc'] & ReturnType<typeof vi.fn>
})

const buildLocal = () => ({
  catalog: null as null | SlashCatalog,
  getHistoryItems: vi.fn((): Msg[] => []),
  getLastUserMsg: vi.fn(() => ''),
  maybeWarn: vi.fn(),
  setCatalog: vi.fn()
})

const buildSession = () => ({
  closeSession: vi.fn(() => Promise.resolve(null)),
  die: vi.fn(),
  dieWithCode: vi.fn(),
  guardBusySessionSwitch: vi.fn(() => false),
  newLiveSession: vi.fn(),
  newSession: vi.fn(),
  resetVisibleHistory: vi.fn(),
  resumeById: vi.fn(),
  setSessionStartedAt: vi.fn()
})

const buildTranscript = () => ({
  page: vi.fn(),
  panel: vi.fn(),
  send: vi.fn(),
  setHistoryItems: vi.fn(),
  sys: vi.fn(),
  trimLastExchange: vi.fn(items => items)
})

const buildVoice = () => ({
  setVoiceEnabled: vi.fn(),
  setVoiceRecordKey: vi.fn(),
  setVoiceTts: vi.fn()
})

interface Ctx {
  slashFlightRef: { current: number }
  composer: ReturnType<typeof buildComposer>
  gateway: ReturnType<typeof buildGateway>
  local: ReturnType<typeof buildLocal>
  session: ReturnType<typeof buildSession>
  transcript: ReturnType<typeof buildTranscript>
  voice: ReturnType<typeof buildVoice>
}
