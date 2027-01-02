import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { MessageLine } from '../components/messageLine.js'
import { Thinking, ToolTrail } from '../components/thinking.js'
import * as textLib from '../lib/text.js'
import { DEFAULT_THEME } from '../theme.js'

const mount = (node: React.ReactElement) => {
  const stdout = new PassThrough()
  const stdin = new PassThrough()
  const stderr = new PassThrough()
  let output = ''

  Object.assign(stdout, { columns: 80, isTTY: false, rows: 24 })
  Object.assign(stdin, { isTTY: false })
  Object.assign(stderr, { isTTY: false })
  stdout.on('data', chunk => {
    output += chunk.toString()
  })

  const instance = renderSync(node, {
    patchConsole: false,
    stderr: stderr as unknown as NodeJS.WriteStream,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  return {
    instance,
    output: () => stripAnsi(output),
    reset: () => {
      output = ''
    }
  }
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('ToolTrail / Thinking single-pass thinkingPreview', () => {
  it('calls thinkingPreview once for settled ToolTrail and preserves cleaned text', () => {
    const spy = vi.spyOn(textLib, 'thinkingPreview')
    const { instance, output } = mount(
      <ToolTrail
        reasoning="(¬_¬) synthesizing...Checking the fix."
        sections={{ thinking: 'expanded' }}
        t={DEFAULT_THEME}
      />
    )

    const frame = output()

    instance.unmount()
    instance.cleanup()

    expect(spy).toHaveBeenCalledTimes(1)
    expect(frame).toContain('Checking the fix.')
    expect(frame).not.toContain('synthesizing...')
    expect(frame).not.toContain('▍')
  })

  it('calls thinkingPreview once for live busy ToolTrail and shows cursor only while streaming', () => {
    const spy = vi.spyOn(textLib, 'thinkingPreview')
    const { instance, output, reset } = mount(
      <ToolTrail
        busy
        reasoning="Live reasoning text."
        reasoningActive
        reasoningStreaming
        sections={{ thinking: 'expanded' }}
        t={DEFAULT_THEME}
      />
    )

    expect(spy).toHaveBeenCalledTimes(1)
    expect(output()).toContain('Live reasoning text.')
    expect(output()).toContain('▍')

    reset()
    instance.rerender(
      <ToolTrail
        busy
        reasoning="Live reasoning text."
        reasoningActive
        reasoningStreaming={false}
        sections={{ thinking: 'expanded' }}
        t={DEFAULT_THEME}
      />
    )

    const pausedFrame = output()

    instance.unmount()
    instance.cleanup()

    // Toggling reasoningStreaming must not re-run thinkingPreview.
    expect(spy).toHaveBeenCalledTimes(1)
    expect(pausedFrame).toContain('Live reasoning text.')
    expect(pausedFrame).not.toContain('▍')
  })

  it('skips thinkingPreview when the thinking section is hidden', () => {
    const spy = vi.spyOn(textLib, 'thinkingPreview')
    const { instance } = mount(
      <ToolTrail reasoning="Hidden reasoning." sections={{ thinking: 'hidden' }} t={DEFAULT_THEME} />
    )

    instance.unmount()
    instance.cleanup()

    expect(spy).not.toHaveBeenCalled()
  })

  it('does not call thinkingPreview inside Thinking when preCleaned is true', () => {
    const spy = vi.spyOn(textLib, 'thinkingPreview')
    const { instance, output } = mount(
      <Thinking active={false} mode="full" preCleaned reasoning="Already cleaned line." t={DEFAULT_THEME} />
    )

    const frame = output()

    instance.unmount()
    instance.cleanup()

    expect(spy).not.toHaveBeenCalled()
    expect(frame).toContain('Already cleaned line.')
  })

  it('forwards busy and reasoningStreaming through MessageLine without double cleaning', () => {
    const spy = vi.spyOn(textLib, 'thinkingPreview')
    const msg = {
      isLiveReasoning: true,
      kind: 'trail' as const,
      role: 'system' as const,
      text: '',
      thinking: '(¬_¬) synthesizing...Live trail reasoning.'
    }

    const { instance, output } = mount(
      <MessageLine
        busy
        cols={80}
        liveDetails
        msg={msg}
        reasoningActive
        reasoningStreaming
        sections={{ thinking: 'expanded' }}
        t={DEFAULT_THEME}
      />
    )

    const frame = output()

    instance.unmount()
    instance.cleanup()

    expect(spy).toHaveBeenCalledTimes(1)
    expect(frame).toContain('Live trail reasoning.')
    expect(frame).not.toContain('synthesizing...')
    expect(frame).toContain('▍')
  })
})
