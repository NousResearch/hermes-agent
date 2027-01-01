import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PreviewPane } from './preview-pane'

vi.mock('./real-profile-consent-dialog', () => ({
  RealProfileConsentDialog: () => null
}))

describe('PreviewPane annotate', () => {
  afterEach(cleanup)

  it('skips an annotate pick whose rect was lost crossing the process boundary', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement & Record<string, unknown>
    let waitCount = 0
    let releaseEnd: ((event: unknown) => void) | undefined
    Object.assign(webview, {
      executeJavaScript: vi.fn(async (code: string) => {
        if (code.includes('.wait()')) {
          waitCount += 1

          // The first pick comes back without its rect (#137992) — a value
          // that crossed executeJavaScript, where the in-page emitter's
          // TypeScript shape is not a guarantee. The second wait parks so the
          // skipped pick's state update actually reaches a render.
          if (waitCount === 1) {
            return { type: 'pick-area' }
          }

          return new Promise(resolve => {
            releaseEnd = resolve
          })
        }

        return undefined
      }),
      getWebContentsId: () => 7
    })

    fireEvent.click(rendered.getByRole('button', { name: 'Annotate' }))

    // Before the guard this built a draft with rect undefined, and flushing
    // that render threw "reading 'x'" inside placeAnnotateCard — killing the
    // pane. After it, the loop skips the pick and parks on the next wait.
    await act(async () => {})
    expect(waitCount).toBe(2)
    expect(rendered.container.querySelector('[data-annotate-card]')).toBeNull()

    await act(async () => {
      releaseEnd?.({ type: 'end' })
    })
  })

  it('changes and deletes a saved comment, and leaves the others their number', async () => {
    let rendered!: ReturnType<typeof render>
    const url = 'http://localhost:5174'
    await act(async () => {
      rendered = render(<PreviewPane target={{ kind: 'url', label: 'Preview', source: url, url }} />)
    })

    const rect = { height: 20, width: 80, x: 10, y: 10 }
    let answer!: (event: unknown) => void
    let marks: { number: number }[] = []
    Object.assign(rendered.container.querySelector('webview')!, {
      executeJavaScript: vi.fn(async (code: string) => {
        marks = JSON.parse(code.match(/showPins\((\[.*\]), /)?.[1] ?? 'null') ?? marks

        return code.includes('.wait()') ? new Promise(resolve => (answer = resolve)) : undefined
      }),
      getTitle: () => 'Page',
      getURL: () => url,
      getWebContentsId: () => 7
    })

    const press = (name: string) => act(async () => void fireEvent.click(rendered.getByRole('button', { name })))
    const happens = (event: unknown) => act(async () => answer(event))
    const note = async () => (await rendered.findByRole('textbox', { name: 'Add a comment...' })) as HTMLInputElement

    const save = async (text: string) => {
      fireEvent.change(await note(), { target: { value: text } })
      await press('Save')
    }

    await press('Annotate')

    for (const text of ['one', 'two', 'three']) {
      await happens({ page: rect, rect, type: 'pick-area' })
      await note()
      expect(rendered.queryByRole('button', { name: 'Delete' })).toBeNull()
      await save(text)
    }

    await happens({ number: 1, rect, type: 'open-pin' })
    expect((await note()).value).toBe('one')
    expect(rendered.getByRole('form', { name: 'Comment 1' })).toBeTruthy()
    await save('one, changed')
    await happens({ number: 1, rect, type: 'open-pin' })
    expect((await note()).value).toBe('one, changed')
    await press('Delete')
    expect(marks.map(({ number }) => number)).toEqual([2, 3])
    await happens({ number: 3, rect, type: 'open-pin' })
    expect((await note()).value).toBe('three')
    await happens({ type: 'end' })
  })
})
