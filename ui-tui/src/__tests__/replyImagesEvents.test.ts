// The local images a reply embeds hang under its final row (turnController.withFinalReply), live
// and when a previewed interim already showed the text.
import { mkdtempSync, rmSync, writeFileSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'

import { beforeEach, describe, expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { turnController } from '../app/turnController.js'
import { resetTurnState } from '../app/turnStore.js'
import { resetUiState } from '../app/uiStore.js'
import type { Msg } from '../types.js'

const ref = <T>(current: T) => ({ current })

const buildCtx = (appended: Msg[]) =>
  ({
    composer: {
      dequeue: () => undefined,
      queueEditRef: ref<null | number>(null),
      sendQueued: vi.fn(),
      setInput: vi.fn()
    },
    gateway: { gw: { request: vi.fn(async () => null) }, rpc: vi.fn(async () => null) },
    session: {
      STARTUP_RESUME_ID: '',
      colsRef: ref(80),
      newSession: vi.fn(),
      resetSession: vi.fn(),
      resumeById: vi.fn(),
      setCatalog: vi.fn()
    },
    submission: { submitRef: { current: vi.fn() } },
    system: { bellOnComplete: false, sys: vi.fn() },
    transcript: { appendMessage: (msg: Msg) => appended.push(msg), panel: vi.fn(), setHistoryItems: vi.fn() },
    voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
  }) as any

describe('reply images', () => {
  beforeEach(() => {
    resetUiState()
    resetTurnState()
    turnController.fullReset()
  })

  it("hangs the reply's own local images under it, previewed replies included", () => {
    const dir = mkdtempSync(join(process.env.TMPDIR || tmpdir(), 'reply-images-'))
    const [chart, plot, fenced] = ['chart(1).png', 'plot.png', 'fenced.png'].map(name => join(dir, name))

    for (const path of [chart!, plot!, fenced!]) {
      writeFileSync(path, 'x')
    }

    const reply = [
      ...['a', 'b', 'c', 'd'].map(n => `![missing](${join(dir, `${n}.png`)})`),
      `![chart](${chart} "Q3") and ![again](file://${chart})`,
      `MEDIA:${plot}`,
      '````markdown',
      '```',
      `![in a fence](${fenced})`,
      '```',
      '````',
      '![remote](https://example.com/a.png) ![text](notes.txt)'
    ].join('\n')

    const images = (previewed: boolean) => {
      const appended: Msg[] = []
      const onEvent = createGatewayEventHandler(buildCtx(appended))

      onEvent({ payload: {}, type: 'message.start' } as any)

      if (previewed) {
        onEvent({ payload: { already_streamed: true, text: reply }, type: 'message.interim' } as any)
      }

      onEvent({ payload: { response_previewed: previewed, text: reply }, type: 'message.complete' } as any)

      return appended.filter(m => m.role === 'assistant' && m.text).map(m => m.images)
    }

    // Missing files never use up the limit; fenced, remote and non-image embeds never count.
    expect(images(false)).toEqual([[chart, plot]])
    expect(images(true)).toEqual([[chart, plot]])
    rmSync(dir, { force: true, recursive: true })
  })
})
