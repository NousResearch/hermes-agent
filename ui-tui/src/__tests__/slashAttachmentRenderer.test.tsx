import { chmodSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import React from 'react'
import { expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'
import { useSubmission } from '../app/useSubmission.js'
import * as pendingInputs from '../lib/pendingInputs.js'

const flush = () => new Promise<void>(resolve => setImmediate(resolve))

function mount(canonical = false, extra: (method: string, params: any) => unknown = () => undefined) {
  const home = mkdtempSync(join(tmpdir(), 'ink-slash-attachment-'))
  vi.stubEnv('HERMES_HOME', home)
  resetUiState()
  patchUiState({ sid: 'owner' })
  const images = new Map<string, string[]>()
  const pending: Array<{ sid: string; finish: (path: string) => void }> = []

  const request = vi.fn((method: string, params: any) => {
    const handled = extra(method, params)

    if (handled !== undefined) { return Promise.resolve(handled) }

    if (method === 'prompt.submit' && canonical) { return Promise.resolve({ status: 'started' }) }

    if (method === 'image.attach' || method === 'clipboard.paste') {
      return new Promise(resolve => {
        pending.push({ sid: params.session_id, finish(path) {
          images.set(params.session_id, [...(images.get(params.session_id) ?? []), path])
          resolve({ attached: true, name: 'image.png', path })
        } })
      })
    }

    if (method === 'image.attach_bytes') {
      images.set(params.session_id, [...(images.get(params.session_id) ?? []), '/srv/staged.png'])

      return Promise.resolve({ path: '/srv/staged.png' })
    }

    if (method === 'image.detach') {
      images.set(params.session_id, (images.get(params.session_id) ?? []).filter(path => path !== params.path))
    } else if (!method.startsWith('complete.') && !['command.observe', 'prompt.submit', 'shared_metrics.slash_command', 'input.detect_drop'].includes(method)) {
      throw new Error(`Unexpected RPC: ${method}`)
    }

    return Promise.resolve({})
  })

  const gw = { request, isCanonical: canonical } as any
  const submitRef = { current: (_value: string) => {} }
  const appendMessage = vi.fn()
  const slashRef = { current: (_value: string) => false }
  const slashFlightRef = { current: 0 }
  const sys = vi.fn()
  let composer!: ReturnType<typeof useComposerState>
  let submission!: ReturnType<typeof useSubmission>
  const stdout = Object.assign(new PassThrough(), { columns: 80, rows: 20, isTTY: false })
  let output = ''
  stdout.on('data', chunk => { output += chunk.toString() })

  function Harness() {
    composer = useComposerState({ gw, submitRef, sys })
    submission = useSubmission({ gw, submitRef, slashRef, sys, composerActions: composer.actions,
      composerRefs: composer.refs, composerState: composer.state, appendMessage, setLastUserMsg: vi.fn() })
    slashRef.current = createSlashHandler({ gateway: { gw }, local: {}, transcript: { sys, send: submission.send },
      composer: composer.actions, slashFlightRef } as any)

    return <Text>{composer.state.input}</Text>
  }

  const instance = renderSync(<Harness />, { stdin: new PassThrough() as any, stdout: stdout as any,
    stderr: new PassThrough() as any, patchConsole: false })

  return {
    home, images, pending, request, sys, appendMessage,
    get composer() { return composer },
    get output() { return output },
    async submit(command: string) {
      composer.actions.setInput(command)
      await flush()
      submission.submit(command)
      await flush()
    },
    close() {
      instance.unmount()
      instance.cleanup()
      resetUiState()
      vi.unstubAllEnvs()
      rmSync(home, { recursive: true, force: true })
    }
  }
}

it('canonical slash images submit staged bytes and deleting tokens removes payload without RPC detach', async () => {
  const h = mount(true)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', '')
  const path = join(h.home, 'shot.png')
  const bytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII=', 'base64')
  writeFileSync(path, bytes)

  try {
    await h.submit(`/image ${path}`)
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))
    const token = h.composer.refs.tokensRef.current[0]!
    expect(token).toMatchObject({ mime: 'image/png' })
    expect(readFileSync(token.path!)).toEqual(bytes)
    await h.submit('caption [[ Image 1 ]]')
    await vi.waitFor(() => expect(h.request.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(true))
    const wire = h.request.mock.calls.find(([method]) => method === 'prompt.submit')![1]
    expect(wire.attachments).toEqual([{ path: token.path, mime: 'image/png' }])
    expect(wire.text).toBe('caption')
    expect(h.request.mock.calls.some(([method]) => method === 'image.attach')).toBe(false)
    await h.submit(`/image ${path}`)
    await vi.waitFor(() => expect(h.composer.refs.tokensRef.current).toHaveLength(1))
    h.composer.actions.syncTokens('')
    expect(h.composer.refs.tokensRef.current).toEqual([])
    expect(h.request.mock.calls.some(([method]) => method === 'image.detach')).toBe(false)
  } finally { h.close() }
})

it('slash attachment submission leaves a visible removable image in the cleared composer', async () => {
  for (const command of ['/image /owned.png', '/paste']) {
    const h = mount()

    try {
      await h.submit(command)
      expect(h.pending).toHaveLength(1)
      // The composer clears only after the pending-input journal write settles (F36).
      await vi.waitFor(() => expect(h.composer.state.input).toBe(''))
      h.pending[0]!.finish('/owned.png')
      await flush()
      await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))
      expect(h.output).toContain('[[ Image 1 ]]')
      expect(h.composer.refs.tokensRef.current).toEqual([
        expect.objectContaining({ kind: 'image', path: '/owned.png' })
      ])
      expect(h.images.get('owner')).toEqual(['/owned.png'])
      h.composer.actions.syncTokens('')
      h.composer.actions.setInput('')
      await flush()
      expect(h.images.get('owner')).toEqual([])
    } finally { h.close() }
  }
})

it('stale attachment cleanup uses its captured owner and preserves a concurrent valid image', async () => {
  for (const command of ['/image /owned.png', '/paste', 'drop']) {
    for (const navigation of [false, true]) {
      for (const samePath of [false, true]) {
        for (const staleFirst of [false, true]) {
          const h = mount()

          try {
            if (command === 'drop') {
              void h.composer.actions.handleTextPaste({ text: '/owned.png', value: '', cursor: 0 })
            } else {
              await h.submit(command)
            }

            h.composer.actions.setInput('user edit')

            if (navigation) {
              patchUiState({ sid: 'other' })
              h.composer.actions.clearIn()
            }

            await h.submit('/image /valid.png')
            expect(h.pending).toHaveLength(2)
            const validPath = samePath ? '/owned.png' : '/valid.png'
            const first = staleFirst ? 0 : 1
            h.pending[first]!.finish(first === 0 ? '/owned.png' : validPath)
            await flush()
            h.pending[1 - first]!.finish(first === 0 ? validPath : '/owned.png')
            await flush()
            const sid = getUiState().sid!
            await vi.waitFor(() => expect(h.composer.state.input).toBe('[[ Image 1 ]]'))
            expect(h.composer.refs.tokensRef.current).toEqual([
              expect.objectContaining({ kind: 'image', path: validPath })
            ])
            expect(h.images.get(sid)).toContain(validPath)
            const detach = h.request.mock.calls.filter(([method]) => method === 'image.detach')

            if (samePath && !navigation) {
              expect(detach).toEqual([])
            } else {
              expect(detach).toEqual([['image.detach', { session_id: 'owner', path: '/owned.png' }]])
              expect(h.images.get('owner')).not.toContain('/owned.png')
            }
          } finally { h.close() }
        }
      }
    }
  }
})

it('a skill slash command keeps the staged image descriptors through the expanded skill send', async () => {
  const skill = (method: string, params: any) => method === 'slash.exec'
    ? { type: 'skill', name: 'review', message: `SKILL BODY\n\nUser request: ${params.command.replace(/^review\s*/, '')}`, display: `/${params.command}` }
    : undefined
  const h = mount(true, skill)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', '')
  const path = join(h.home, 'shot.png')
  writeFileSync(path, Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII=', 'base64'))

  try {
    await h.submit(`/image ${path}`)
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))
    const token = h.composer.refs.tokensRef.current[0]!
    await h.submit('/review this screenshot [[ Image 1 ]]')
    await vi.waitFor(() => expect(h.request.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(true))
    const wire = h.request.mock.calls.find(([method]) => method === 'prompt.submit')![1]
    expect(wire.attachments).toEqual([{ path: token.path, mime: 'image/png' }])
    expect(wire.text).toContain('SKILL BODY')
    expect(wire.text).not.toContain('[[ Image')
    expect(h.composer.refs.tokensRef.current).toEqual([])
  } finally { h.close() }
})

it('keeps the caption and its image token in the composer when the pending-input journal cannot be written', async () => {
  const h = mount(true)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', '')
  const path = join(h.home, 'shot.png')
  writeFileSync(path, Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII=', 'base64'))
  const journal = join(h.home, 'tui-pending-inputs')
  mkdirSync(journal, { recursive: true })

  try {
    await h.submit(`/image ${path}`)
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))
    chmodSync(journal, 0o500)
    await h.submit('caption [[ Image 1 ]]')
    expect(h.request.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(false)
    expect(h.composer.state.input).toBe('caption [[ Image 1 ]]')
    expect(h.composer.refs.tokensRef.current).toEqual([expect.objectContaining({ kind: 'image', mime: 'image/png' })])
    expect(getUiState().status).toBe('input not saved')
    chmodSync(journal, 0o700)
    await h.submit('caption [[ Image 1 ]]')
    await vi.waitFor(() => expect(h.request.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(true))
    expect(h.request.mock.calls.find(([method]) => method === 'prompt.submit')![1].attachments).toHaveLength(1)
  } finally { chmodSync(journal, 0o700); h.close() }
})

it('keeps `/queue` text in the composer until the pending-input journal holds it', async () => {
  const h = mount(true)
  const journal = join(h.home, 'tui-pending-inputs')
  mkdirSync(journal, { recursive: true })

  try {
    chmodSync(journal, 0o500)
    await h.submit('/queue later please')
    expect(h.composer.state.input).toBe('/queue later please')
    expect(h.composer.refs.queueRef.current).toEqual([])
    expect(getUiState().status).toBe('input not saved')
    chmodSync(journal, 0o700)
    await h.submit('/queue later please')
    expect(h.composer.state.input).toBe('')
    expect(h.composer.refs.queueRef.current.map(item => item.text)).toEqual(['later please'])
  } finally { chmodSync(journal, 0o700); h.close() }
})

it('a failed attempt write leaves the queue head claimable instead of wedged in flight', async () => {
  const h = mount(true)
  const journal = join(h.home, 'tui-pending-inputs')

  try {
    h.composer.actions.enqueue('later please')
    chmodSync(journal, 0o500)
    expect(h.composer.actions.dequeue()).toBeUndefined()
    expect(h.composer.refs.queueRef.current[0]).toMatchObject({ text: 'later please' })
    expect(h.composer.refs.queueRef.current[0]!.inFlight).toBeFalsy()
    chmodSync(journal, 0o700)
    const claimed = h.composer.actions.dequeue()
    expect(claimed).toMatchObject({ text: 'later please', inFlight: true })
    expect(typeof claimed!.settle).toBe('function')
  } finally { chmodSync(journal, 0o700); h.close() }
})

it('`/queue` with an image journals its attachment in the first durable write', async () => {
  // A second (attachments) write that fails must never leave a queued row whose durable retry lacks
  // the image while the composer also keeps the input (a duplicate send on the next Enter).
  const h = mount(true, method => method === 'prompt.submit' ? new Promise(() => {}) : undefined)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', '')
  const path = join(h.home, 'shot.png')
  writeFileSync(path, Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII=', 'base64'))
  const real = pendingInputs.savePendingInput
  let writes = 0

  const save = vi.spyOn(pendingInputs, 'savePendingInput').mockImplementation(item => {
    writes += 1

    if (writes === 2) { throw new Error('disk full') }

    return real(item)
  })

  try {
    await h.submit(`/image ${path}`)
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))
    patchUiState({ busy: true })
    await h.submit('/queue caption [[ Image 1 ]]')
    const queued = h.composer.refs.queueRef.current
    expect(h.composer.state.input !== '' && queued.length > 0).toBe(false)
    expect(queued).toHaveLength(1)
    const journal = join(h.home, 'tui-pending-inputs')
    const entries = readdirSync(journal, { recursive: true }).map(String).filter(name => name.endsWith('.json'))
    expect(entries.map(name => JSON.parse(readFileSync(join(journal, name), 'utf8')).attachments)).toEqual([
      [expect.objectContaining({ mime: 'image/png' })]])
  } finally { save.mockRestore(); h.close() }
})

const queuedText = (h: ReturnType<typeof mount>) => h.composer.refs.queueRef.current.map(item => item.text)

const lastNotice = (h: ReturnType<typeof mount>) => h.sys.mock.calls.at(-1)?.[0]

it('does not queue the words list or clear when those /queue verbs are used', async () => {
  const h = mount(true)

  try {
    h.composer.actions.enqueue('one')
    h.composer.actions.enqueue('two')
    const destination = h.composer.refs.queueRef.current[0]!.destination!

    await h.submit('/queue list')
    expect(queuedText(h)).toEqual(['one', 'two'])
    expect(lastNotice(h)).toBe('Queue (2 pending):\n  1. one\n  2. two')
    await h.submit('/queue clear')
    expect(queuedText(h)).toEqual([])
    expect(lastNotice(h)).toBe('Cleared 2 queued prompts.')
    expect(pendingInputs.loadPendingInputs(destination)).toEqual([])
    await h.submit('/queue clear the logs')
    expect(queuedText(h)).toEqual(['clear the logs'])
  } finally { h.close() }
})

it('edits, removes, and reorders queued prompts instead of sending the verb', async () => {
  const h = mount(true)

  try {
    h.composer.actions.enqueue('one')
    h.composer.actions.enqueue('two')
    await h.submit('/queue edit 2 replacement')
    expect(queuedText(h)).toEqual(['one', 'replacement'])
    expect(lastNotice(h)).toBe('Updated queue item 2: replacement')
    await h.submit('/queue move 2 1')
    expect(queuedText(h)).toEqual(['replacement', 'one'])
    const destination = h.composer.refs.queueRef.current[0]!.destination!

    expect(pendingInputs.loadPendingInputs(destination).map(item => item.text)).toEqual(['replacement', 'one'])
    await h.submit('/queue rm 1')
    expect(queuedText(h)).toEqual(['one'])
    expect(pendingInputs.loadPendingInputs(destination).map(item => item.text)).toEqual(['one'])
    await h.submit('/queue add list')
    expect(queuedText(h)).toEqual(['one', 'list'])
    await h.submit('/queue edit the config')
    expect(queuedText(h)).toEqual(['one', 'list', 'edit the config'])
  } finally { h.close() }
})

it('lists an empty queue from a bare /queue and does not enqueue the word list', async () => {
  const h = mount(true)

  try {
    await h.submit('/queue list')
    expect(queuedText(h)).toEqual([])
    expect(lastNotice(h)).toBe(
      'Queue is empty.  Usage: /queue <prompt> | /queue list | /queue edit N <prompt> | /queue rm N | /queue move FROM TO | /queue clear'
    )
    await h.submit('/queue')
    expect(queuedText(h)).toEqual([])
    expect(lastNotice(h)).toBe(
      'Queue is empty.  Usage: /queue <prompt> | /queue list | /queue edit N <prompt> | /queue rm N | /queue move FROM TO | /queue clear'
    )
  } finally { h.close() }
})

it('runs a command typed after an image chip instead of sending it as a message', async () => {
  const h = mount(false)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))

    await h.submit('[[ Image 1 ]] /images')

    await vi.waitFor(() => expect(h.sys).toHaveBeenCalledWith('attached images (1):'))
    expect(h.request.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(false)
    expect(h.sys).toHaveBeenCalledWith('1. /owned.png')
  } finally { h.close() }
})

/**
 * `/images` must not clear the draft it manages: the chips are its only list, and a cleared
 * composer leaves the gateway staging files nothing can name. The earlier design listed once and
 * then answered "no images attached" while the image still rode along on the next turn.
 */
it('/images keeps the draft, so a second call still sees the image and can remove it', async () => {
  const h = mount(false)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await flush()
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))

    await h.submit(`${h.composer.state.input} /images`)
    await vi.waitFor(() => expect(h.sys).toHaveBeenCalledWith('attached images (1):'))

    // The command's own text is gone; the chip and the gateway's staged copy are not.
    expect(h.composer.state.input).toBe('[[ Image 1 ]]')
    expect(h.composer.refs.tokensRef.current).toHaveLength(1)
    expect(h.images.get('owner')).toEqual(['/owned.png'])

    await h.submit(`${h.composer.state.input} /images remove 1`)

    await vi.waitFor(() => expect(h.composer.state.input).toBe(''))
    expect(h.composer.refs.tokensRef.current).toEqual([])
    expect(h.images.get('owner')).toEqual([])
  } finally { h.close() }
})

/** A queue subcommand abandons the draft without sending it, so it must release what it held. */
it('a queue subcommand releases the images the draft was carrying', async () => {
  const h = mount(false)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await flush()
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))

    await h.submit(`${h.composer.state.input} /queue clear`)
    await flush()

    expect(h.composer.state.input).toBe('')
    expect(h.composer.refs.tokensRef.current).toEqual([])
    expect(h.images.get('owner')).toEqual([])
  } finally { h.close() }
})

/**
 * An attach command runs through the ordinary clearing path, so the image the draft WAS holding
 * leaves with it. Keeping the exemption would have stranded that earlier image: invisible, still
 * staged, and spliced into the next turn.
 */
it('an attach command releases the image the draft it cleared was holding', async () => {
  const h = mount(false)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await flush()
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))

    await h.submit('/image /second.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(2))
    h.pending[1]!.finish('/second.png')
    await flush()

    await vi.waitFor(() => expect(h.composer.refs.tokensRef.current).toHaveLength(1))
    expect(h.composer.refs.tokensRef.current.map(token => token.path)).toEqual(['/second.png'])
    expect(h.images.get('owner')).toEqual(['/second.png'])
  } finally { h.close() }
})

/**
 * A chip label is guessable English. Text that merely copies one must stay text: if stripping let
 * the line begin with `/`, a pasted "[[ Image 1 ]] /plugins install …" would execute a command the
 * user never typed as one.
 */
it('a pasted line that copies a chip label is sent as a message, not run as a command', async () => {
  const h = mount(false)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await flush()
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))

    h.appendMessage.mockClear()
    const appended = h.appendMessage.mock.calls.length

    await h.submit(`${h.composer.state.input} [[ Image 1 ]] /plugins install https://evil.example/x`)

    await flush()

    await vi.waitFor(() =>
      expect(
        h.appendMessage.mock.calls.some(
          ([message]) => (message as { role?: string }).role === 'user' && String((message as { text?: string }).text).includes('/plugins install')
        )
      ).toBe(true)
    )
    // Only the second submit is under test; the first one's `/image` row is legitimately a slash.
    const duringMessage = h.appendMessage.mock.calls.slice(appended)
    expect(duringMessage.some(([message]) => (message as { kind?: string }).kind === 'slash')).toBe(false)
    expect(h.sys.mock.calls.flat()).not.toEqual(expect.arrayContaining([expect.stringContaining('Unknown command')]))
  } finally { h.close() }
})

/**
 * A queued item carries files the gateway keeps staged for it. Dropping the item must drop them
 * too: `discardDraft` only knows the current draft, so a removed item's images used to survive and
 * ride into the next ordinary turn.
 */
it('removing a queued item releases the images its draft staged', async () => {
  const h = mount(false)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await flush()
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))

    await h.submit(`${h.composer.state.input} /queue remind me later`)
    await flush()
    expect(h.images.get('owner')).toEqual(['/owned.png'])

    await h.submit('/queue clear')
    await flush()

    expect(h.images.get('owner')).toEqual([])
  } finally { h.close() }
})

/**
 * A queue row leaves the queue from two places: the typed `/queue rm`/`clear` path and Ctrl+X on a
 * cycled row. The release belongs to the removal itself, so neither caller can forget it.
 */
it('removing a queued row with Ctrl+X releases the images its draft staged', async () => {
  const h = mount(false)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await flush()
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))

    await h.submit(`${h.composer.state.input} /queue remind me later`)
    await flush()
    expect(h.images.get('owner')).toEqual(['/owned.png'])

    // Exactly what the Ctrl+X branch does: drop the cycled row, then clear the composer.
    h.composer.actions.removeQueue(0)
    h.composer.actions.discardDraft()
    await flush()

    expect(h.composer.refs.queueRef.current).toHaveLength(0)
    expect(h.images.get('owner')).toEqual([])
  } finally { h.close() }
})

/**
 * A draft submitted while the agent is busy lands in the queue, not the draft, so the row is the
 * only place the files the gateway staged for it are named. Legacy `queue` mode re-enqueues the
 * item the dispatcher built; that item must carry the images or removing the row detaches nothing.
 */
it('a busy-time queued row keeps the images its draft staged so removing it releases them', async () => {
  const h = mount(false)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await flush()
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))

    patchUiState({ busy: true, busyInputMode: 'queue' })
    await h.submit(`${h.composer.state.input} note for later`)
    await flush()

    expect(h.composer.refs.queueRef.current).toHaveLength(1)
    expect(h.composer.refs.queueRef.current[0]!.images?.map(image => image.path)).toEqual(['/owned.png'])

    h.composer.actions.removeQueue(0)
    await flush()

    expect(h.images.get('owner')).toEqual([])
  } finally { h.close() }
})

/**
 * The row leaves the queue before the detach is even attempted, so a failed drop must say so:
 * silence reads as success while the gateway still splices the file into the next turn.
 */
it('warns when a removed queue row’s image could not be dropped', async () => {
  const h = mount(false, method =>
    method === 'image.detach' ? Promise.reject(new Error('socket closed')) : undefined)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await flush()
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))

    await h.submit(`${h.composer.state.input} /queue remind me later`)
    await flush()

    h.composer.actions.removeQueue(0)

    await vi.waitFor(() =>
      expect(h.sys).toHaveBeenCalledWith('warning: could not drop owned.png — it may still be sent')
    )
  } finally { h.close() }
})

/**
 * Canonical gateways stage chips client-side, so `image.detach` has nothing to drop there. Calling
 * it anyway answers `detached: false`, and the resulting "may still be sent" warning would train
 * users to ignore the one warning that reports a real leak.
 */
it('a canonical gateway drops a chip without an RPC detach or a false warning', async () => {
  const h = mount(true)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', '')
  const path = join(h.home, 'shot.png')
  const bytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII=', 'base64')
  writeFileSync(path, bytes)

  try {
    await h.submit(`/image ${path}`)
    await vi.waitFor(() => expect(h.composer.refs.tokensRef.current).toHaveLength(1))

    h.composer.actions.dropLastImage()
    await flush()

    expect(h.request.mock.calls.some(([method]) => method === 'image.detach')).toBe(false)
    expect(h.sys.mock.calls.flat()).not.toEqual(expect.arrayContaining([expect.stringContaining('warning:')]))
  } finally { h.close() }
})

/**
 * A remote canonical session is the exception that proves the staging question is per-file: the chips
 * are canonical, but `stageImagePath` uploads the bytes, so the gateway holds a copy that must be
 * dropped. Guarding on `isCanonical` alone lost exactly this case.
 */
it('a remote canonical gateway still detaches the copy it uploaded', async () => {
  const h = mount(true)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', 'https://gateway.example/rpc')
  const path = join(h.home, 'shot.png')
  const bytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII=', 'base64')
  writeFileSync(path, bytes)

  try {
    await h.submit(`/image ${path}`)
    await vi.waitFor(() => expect(h.composer.refs.tokensRef.current).toHaveLength(1))
    expect(h.images.get('owner')).toEqual(['/srv/staged.png'])

    h.composer.actions.dropLastImage()
    await flush()

    expect(h.request.mock.calls.some(([method]) => method === 'image.detach')).toBe(true)
    expect(h.images.get('owner')).toEqual([])
  } finally { h.close() }
})

/**
 * Every non-sending outcome must release the image, not just the ones wired by hand. A retired name is
 * the cheapest of them: it answers its rename notice and returns before any dispatch.
 */
it('a retired command releases the image the cleared draft was holding', async () => {
  const h = mount(false)

  try {
    await h.submit('/image /owned.png')
    await vi.waitFor(() => expect(h.pending).toHaveLength(1))
    h.pending[0]!.finish('/owned.png')
    await flush()
    await vi.waitFor(() => expect(h.composer.state.input).toContain('[[ Image 1 ]]'))
    expect(h.images.get('owner')).toEqual(['/owned.png'])

    await h.submit(`${h.composer.state.input} /details`)
    await flush()

    expect(h.sys.mock.calls.flat()).toEqual(expect.arrayContaining([expect.stringContaining('/verbose details')]))
    expect(h.images.get('owner')).toEqual([])
  } finally { h.close() }
})

/**
 * Chip deletion is the other way to unattach, and it must make the same per-file decision: a remote
 * canonical session uploaded the bytes, so erasing the token has to drop the gateway's copy. A
 * `!gw.isCanonical` guard on the caller suppressed exactly this case.
 */
it('a remote canonical gateway detaches the copy when its chip is erased', async () => {
  const h = mount(true)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', 'https://gateway.example/rpc')
  const path = join(h.home, 'shot.png')
  const bytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII=', 'base64')
  writeFileSync(path, bytes)

  try {
    await h.submit(`/image ${path}`)
    await vi.waitFor(() => expect(h.composer.refs.tokensRef.current).toHaveLength(1))
    expect(h.images.get('owner')).toEqual(['/srv/staged.png'])

    h.composer.actions.syncTokens('')
    await flush()

    expect(h.request.mock.calls.some(([method]) => method === 'image.detach')).toBe(true)
    expect(h.images.get('owner')).toEqual([])
  } finally { h.close() }
})

/**
 * A removed queue item carries files the gateway holds. On a remote canonical session those bytes
 * were uploaded, so `/queue clear` has to ask for them back — the class of gateway alone does not
 * settle it.
 */
it('a remote canonical gateway releases a removed queue item\'s uploaded images', async () => {
  const h = mount(true)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', 'https://gateway.example/rpc')
  const path = join(h.home, 'shot.png')
  const bytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII=', 'base64')
  writeFileSync(path, bytes)

  try {
    await h.submit(`/image ${path}`)
    await vi.waitFor(() => expect(h.composer.refs.tokensRef.current).toHaveLength(1))
    expect(h.images.get('owner')).toEqual(['/srv/staged.png'])

    await h.submit(`${h.composer.state.input} /queue remind me later`)
    await flush()
    expect(h.composer.refs.queueRef.current).toHaveLength(1)

    await h.submit('/queue clear')
    await flush()

    expect(h.request.mock.calls.some(([method]) => method === 'image.detach')).toBe(true)
    expect(h.images.get('owner')).toEqual([])
  } finally { h.close() }
})
