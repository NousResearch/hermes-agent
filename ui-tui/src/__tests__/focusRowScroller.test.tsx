import { PassThrough } from 'stream'

import { Box, renderSync, ScrollBox, type ScrollBoxHandle, Text } from '@hermes/ink'
import React, { type RefObject, useLayoutEffect, useRef, useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $overlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { FocusRowScroller } from '../components/rewindFocus.js'
import { useVirtualHistory } from '../hooks/useVirtualHistory.js'

const ROWS = 60
const MATCH = 20
const WORDS = Array.from({ length: 80 }, (_, i) => `word${i}`).join(' ')
const ALWAYS = () => true

let unmount = () => {}

afterEach(() => {
  unmount()
  resetOverlayState()
})

interface Exposed {
  offsets: ArrayLike<number>
  scroll: ScrollBoxHandle
  setCols: (cols: number) => void
  setRow: (row: null | number) => void
}

/** The app's transcript in miniature: rows keyed on the width, heights only estimated until mounted. */
function Transcript({ expose }: { expose: { current: Exposed | null } }) {
  const scrollRef: RefObject<ScrollBoxHandle | null> = useRef(null)
  const [cols, setCols] = useState(100)
  const [row, setRow] = useState<null | number>(null)
  const items = React.useMemo(() => Array.from({ length: ROWS }, (_, i) => ({ key: `${i}:c${cols}` })), [cols])
  const vh = useVirtualHistory(scrollRef, items, cols, { coldStartCount: 8, maxMounted: 30, overscan: 5 })

  useLayoutEffect(() => {
    expose.current = { offsets: vh.offsets, scroll: scrollRef.current!, setCols, setRow }
  }, [expose, vh.offsets])

  return (
    <>
      <ScrollBox flexDirection="column" height={20} ref={scrollRef} stickyScroll>
        <Box flexDirection="column">
          <Box height={vh.topSpacer} />
          {items.slice(vh.start, vh.end).map(item => (
            <Box flexDirection="column" key={item.key} ref={vh.measureRef(item.key)}>
              <Text>{WORDS}</Text>
            </Box>
          ))}
          <Box height={vh.bottomSpacer} />
        </Box>
      </ScrollBox>
      <FocusRowScroller
        active={row !== null}
        count={ROWS}
        offsets={vh.offsets}
        restore={ALWAYS}
        row={row ?? -1}
        scrollRef={scrollRef}
      />
    </>
  )
}

const pause = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

const open = async () => {
  const stdout = Object.assign(new PassThrough(), { columns: 100, isTTY: true, rows: 30 })
  const stdin = Object.assign(new PassThrough(), { isTTY: false })
  const expose = { current: null as Exposed | null }

  stdout.on('data', () => {})

  const instance = renderSync(<Transcript expose={expose} />, {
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
    await pause(40)
    now().setCols(cols)
    await vi.waitFor(() => expect(now().scroll.getViewportWidth()).toBe(cols), 5000)
    await pause(200)
  }

  const focus = async (row: null | number) => {
    now().setRow(row)
    await pause(250)
  }

  const scrollBy = async (rows: number) => {
    now().scroll.scrollBy(rows)
    await vi.waitFor(() => expect(now().scroll.getPendingDelta()).toBe(0), 5000)
    await pause(200)
  }

  // Screen line of the row's first line: 0 is the viewport top, 20 is below the last line.
  const lineOf = (row: number) => now().offsets[row]! - now().scroll.getScrollTop()

  const topRow = () => {
    let row = 0

    while (row < ROWS - 1 && now().offsets[row + 1]! <= now().scroll.getScrollTop()) {
      row++
    }

    return row
  }

  await vi.waitFor(() => expect(now().scroll.getViewportHeight()).toBe(20), 5000)
  await pause(200)

  return { focus, lineOf, resize, scrollBy, topRow }
}

describe('the scroller /find and rewind browsing share', () => {
  it('keeps the match on screen through resizes, and closing returns to the message read before', async () => {
    const { focus, lineOf, resize, scrollBy, topRow } = await open()

    await scrollBy(-60)

    const reading = topRow()

    await focus(MATCH)
    expect(lineOf(MATCH)).toBe(2)

    for (const cols of [50, 130, 60]) {
      await resize(cols)
      expect(lineOf(MATCH), `at ${cols} columns`).toBeGreaterThanOrEqual(0)
      expect(lineOf(MATCH), `at ${cols} columns`).toBeLessThan(10)
    }

    await focus(null)
    expect(topRow()).toBe(reading)
  })

  it('leaves a reader who scrolled away from the match where they scrolled to', async () => {
    const { focus, lineOf, scrollBy } = await open()

    await focus(MATCH)

    // Each step mounts rows above the match for the first time, which moves the match's offset.
    for (let step = 1; step <= 4; step++) {
      const before = lineOf(MATCH)

      await scrollBy(-10)
      expect(lineOf(MATCH), `step ${step}`).toBeGreaterThan(before)
    }
  })

  it('stays open when a reply finishes', () => {
    const find = { getRows: () => [], query: 'retry' }

    patchOverlayState({ find })
    resetFlowOverlays()
    expect($overlayState.get().find).toBe(find)
  })
})
