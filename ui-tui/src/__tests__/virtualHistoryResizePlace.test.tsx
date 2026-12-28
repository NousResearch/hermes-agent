import { PassThrough } from 'stream'

import { Box, renderSync, ScrollBox, type ScrollBoxHandle, Text } from '@hermes/ink'
import React, { type RefObject, useLayoutEffect, useRef, useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useVirtualHistory } from '../hooks/useVirtualHistory.js'

const ROWS = 60
const WORDS = Array.from({ length: 80 }, (_, i) => `word${i}`).join(' ')

let unmount = () => {}

afterEach(() => unmount())

interface Exposed {
  offsets: ArrayLike<number>
  scroll: ScrollBoxHandle
  setCols: (cols: number) => void
}

function Transcript({ expose, streaming }: { expose: { current: Exposed | null }; streaming: boolean }) {
  const scrollRef: RefObject<ScrollBoxHandle | null> = useRef(null)
  const [cols, setCols] = useState(100)
  // Keyed on the width like the app's rows: a resize remounts and re-measures them.
  const items = React.useMemo(() => Array.from({ length: ROWS }, (_, i) => ({ key: `${i}:c${cols}` })), [cols])
  const vh = useVirtualHistory(scrollRef, items, cols, { coldStartCount: 8, maxMounted: 30, overscan: 5 })

  useLayoutEffect(() => {
    expose.current = { offsets: vh.offsets, scroll: scrollRef.current!, setCols }
  }, [expose, vh.offsets])

  return (
    <ScrollBox flexDirection="column" height={20} ref={scrollRef} stickyScroll>
      <Box flexDirection="column">
        <Box height={vh.topSpacer} />
        {items.slice(vh.start, vh.end).map(item => (
          <Box flexDirection="column" key={item.key} ref={vh.measureRef(item.key)}>
            <Text>{WORDS}</Text>
          </Box>
        ))}
        <Box height={vh.bottomSpacer} />
        {streaming && Array.from({ length: 100 }, (_, i) => <Text key={i}>{`line ${i}`}</Text>)}
      </Box>
    </ScrollBox>
  )
}

const pause = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

const open = async (streaming: boolean) => {
  const stdout = Object.assign(new PassThrough(), { columns: 100, isTTY: true, rows: 30 })
  const stdin = Object.assign(new PassThrough(), { isTTY: false })
  const expose = { current: null as Exposed | null }

  stdout.on('data', () => {})

  const instance = renderSync(<Transcript expose={expose} streaming={streaming} />, {
    patchConsole: false,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  unmount = () => {
    instance.unmount()
    instance.cleanup()
  }

  const now = () => expose.current!

  const resize = async (cols: number) => {
    stdout.columns = cols
    stdout.emit('resize')
    // Ink lays out at the new width before the app's throttled width state follows, as in a drag.
    await pause(40)
    now().setCols(cols)
    await vi.waitFor(() => expect(now().scroll.getViewportWidth()).toBe(cols), 5000)
    await pause(150)
  }

  const scrollBy = async (rows: number) => {
    now().scroll.scrollBy(rows)
    await vi.waitFor(() => expect(now().scroll.getPendingDelta()).toBe(0), 5000)
    await pause(150)
  }

  await vi.waitFor(() => expect(now().scroll.getViewportHeight()).toBe(20), 5000)
  await pause(150)

  return { now, resize, scrollBy }
}

describe('resizing the terminal', () => {
  it('keeps the row a scrolled-up reader is on, and keeps following when at the end', async () => {
    const { now, resize, scrollBy } = await open(false)

    // The row at the top of the viewport and how far into it, once a reflow has settled.
    const place = () => {
      const { offsets, scroll } = now()
      const top = scroll.getScrollTop()
      let row = 0

      while (row < ROWS - 1 && offsets[row + 1]! <= top) {
        row++
      }

      return { into: (top - offsets[row]!) / (offsets[row + 1]! - offsets[row]!), row }
    }

    await resize(50)
    expect(now().scroll.isSticky()).toBe(true)
    await resize(100)

    await scrollBy(-150)

    const reading = place()

    expect(reading.row).toBeLessThan(ROWS - 10)

    for (const cols of [50, 100, 40, 100]) {
      await resize(cols)
      expect(place().row, `at ${cols} columns`).toBe(reading.row)
      expect(Math.abs(place().into - reading.into), `at ${cols} columns`).toBeLessThan(0.2)
      expect(now().scroll.isSticky(), `at ${cols} columns`).toBe(false)
    }

    now().scroll.scrollToBottom()
    await resize(50)
    expect(now().scroll.isSticky()).toBe(true)
  })

  it('does not pull a reader of the reply being streamed back to the previous message', async () => {
    const { now, resize, scrollBy } = await open(true)

    await scrollBy(-10)

    // Reply lines are one row at any width, so the distance from the end identifies the line.
    const fromEnd = () => now().scroll.getFreshScrollHeight() - now().scroll.getScrollTop()
    const reading = fromEnd()

    await resize(90)
    expect(fromEnd()).toBeLessThanOrEqual(reading)
  })
})
