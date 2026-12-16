import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type * as HermesApi from '@/hermes'
import { editLearningNode, getLearningNode, getMemoryStatus, getStarmapGraph } from '@/hermes'
import type { StarmapGraph, StarmapMemoryCard } from '@/types/hermes'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  editLearningNode: vi.fn(),
  getLearningNode: vi.fn(),
  getMemoryStatus: vi.fn(() => new Promise(() => {})),
  getStarmapGraph: vi.fn()
}))

const { MemoryLayersPanel } = await import('./memory-layers')
const { $starmapGraph, resetStarmapGraph, watchStarmapGraph } = await import('@/store/starmap')
const { PREVIEW_CHARS, matchDetails, rememberedDetails } = await import('./remembered-details')

// The phrase sits well past the preview a result row shows, so only a full-text search finds it.
const LONG_BODY = `Home lab notes. ${'Racks, cables and switches. '.repeat(12)}The NAS backup runs nightly at 03:15 to the garage drive.`

function card(
  source: StarmapMemoryCard['source'],
  title: string,
  body: string,
  fingerprint: string
): StarmapMemoryCard {
  return { body, dateSource: 'file', fingerprint, source, timestamp: 1_700_000_000, title }
}

function graph(memory: StarmapMemoryCard[]): StarmapGraph {
  return { clusters: [], edges: [], memory, nodes: [], stats: {} }
}

const ALPHA_PIN = { connectionId: null, profile: 'alpha' }

const ALPHA = graph([
  card('memory', 'Home lab notes.', LONG_BODY, 'aaa111'),
  card('profile', 'Prefers metric units', 'Prefers metric units and 24-hour time.', 'bbb222')
])

afterEach(() => {
  cleanup()
  vi.mocked(getStarmapGraph).mockReset()
  vi.mocked(getLearningNode).mockReset()
  vi.mocked(editLearningNode).mockReset()
  vi.mocked(getMemoryStatus).mockClear()
})

describe('remembered details search', () => {
  it('finds a phrase past the preview and files dates by where they came from', () => {
    expect(LONG_BODY.indexOf('NAS backup')).toBeGreaterThan(PREVIEW_CHARS)
    const details = rememberedDetails(ALPHA)

    const [hit] = matchDetails(details, 'nas BACKUP nightly', 'all')
    expect(hit.detail.id).toBe('memory:memory:0:aaa111')
    expect(hit.beyondPreview).toBe(true)
    expect(hit.snippet).toContain('NAS backup runs nightly')

    expect(matchDetails(details, '', 'profile').map(m => m.detail.title)).toEqual(['Prefers metric units'])
    expect(matchDetails(details, '', 'environment').map(m => m.detail.title)).toEqual(['Home lab notes.'])
    // A file save time is never a per-entry date; only an entry-dated card leaves "unverified".
    expect(matchDetails(details, '', 'unverified')).toHaveLength(2)
    const dated = rememberedDetails(graph([{ ...ALPHA.memory[1], dateSource: 'entry' }]))
    expect(matchDetails(dated, '', 'unverified')).toHaveLength(0)
  })
})

describe('Memory Layers remembered-details shortcut', () => {
  it('shows legacy entries without reading or editing a row by position', async () => {
    vi.mocked(getStarmapGraph).mockResolvedValue(graph([card('memory', 'Legacy note', 'Legacy body', '')]))
    render(<MemoryLayersPanel profile="alpha" provider="" />)
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    fireEvent.click(await screen.findByText('Legacy note'))
    expect(await screen.findByText('Legacy body')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull()
    expect(getLearningNode).not.toHaveBeenCalled()
  })

  it('searches full text, opens the entry, edits via the Journey path and clears on a profile switch', async () => {
    let resolveAlphaReload: (value: StarmapGraph) => void = () => {}

    vi.mocked(getStarmapGraph).mockImplementation(scope =>
      typeof scope === 'object' && scope?.profile === 'alpha'
        ? vi.mocked(getStarmapGraph).mock.calls.length > 1
          ? new Promise(resolve => (resolveAlphaReload = resolve))
          : Promise.resolve(ALPHA)
        : Promise.resolve(graph([]))
    )
    vi.mocked(editLearningNode).mockResolvedValue({ message: '', ok: true })

    const view = render(
      <StrictMode>
        <MemoryLayersPanel profile="alpha" provider="" />
      </StrictMode>
    )

    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    const dialog = await screen.findByTestId('remembered-details')
    await within(dialog).findByText('Prefers metric units')

    fireEvent.change(within(dialog).getByRole('textbox'), { target: { value: 'garage drive' } })
    const results = within(dialog).getByTestId('remembered-details-results')
    expect(within(results).getAllByRole('button')).toHaveLength(1)
    expect(results.textContent).toContain('Match further in:')

    fireEvent.click(within(results).getByRole('button'))
    expect(getStarmapGraph).toHaveBeenCalledWith(ALPHA_PIN, { fullMemory: true })
    // The list already holds the whole body: the entry opens from it with no second read.
    expect(screen.getByTestId('remembered-detail-text').textContent).toBe(LONG_BODY)
    expect(getLearningNode).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: 'Edit' }))
    expect((screen.getByRole('textbox', { name: 'Edit' }) as HTMLTextAreaElement).value).toBe(LONG_BODY)
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit' }), { target: { value: 'NAS backup moved to 04:00.' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() =>
      expect(editLearningNode).toHaveBeenCalledWith('memory:memory:0:aaa111', 'NAS backup moved to 04:00.', ALPHA_PIN)
    )

    // The post-save reload for alpha is still in flight when the page switches to beta.
    await waitFor(() => expect(getStarmapGraph).toHaveBeenCalledTimes(2))
    view.rerender(
      <StrictMode>
        <MemoryLayersPanel profile="beta" provider="" />
      </StrictMode>
    )
    await waitFor(() => expect(screen.queryByTestId('remembered-details')).toBeNull())

    await act(async () => resolveAlphaReload(ALPHA))

    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    const fresh = await screen.findByTestId('remembered-details')
    await within(fresh).findByText('Nothing saved yet.')
    expect((within(fresh).getByRole('textbox') as HTMLInputElement).value).toBe('')
    expect(within(fresh).getByRole('button', { name: /^All/ }).getAttribute('aria-pressed')).toBe('true')
    expect(getStarmapGraph).toHaveBeenLastCalledWith({ connectionId: null, profile: 'beta' }, { fullMemory: true })
    expect(fresh.textContent).not.toContain('Prefers metric units')
  })

  it('keeps a save on the machine its entry came from and resets on a same-profile machine switch', async () => {
    const PIN_A = { connectionId: 'gw-a', profile: 'default' }
    let finishSave: (value: { message: string; ok: boolean }) => void = () => {}

    $apiRequestScope.set({ connectionId: 'gw-a', profile: 'default' })
    vi.mocked(getStarmapGraph).mockImplementation(async scope =>
      typeof scope === 'object' && scope?.connectionId === 'gw-a' ? ALPHA : graph([])
    )
    vi.mocked(editLearningNode).mockImplementation(() => new Promise(resolve => (finishSave = resolve)))

    render(<MemoryLayersPanel provider="" />)
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    fireEvent.click(await screen.findByText('Home lab notes.'))
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit' }), { target: { value: 'moved' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    expect(screen.getByRole('button', { name: 'Back to results' }).hasAttribute('disabled')).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Back to results' }))
    const readsBefore = vi.mocked(getStarmapGraph).mock.calls.length
    await act(async () => finishSave({ message: '', ok: true }))
    expect(getStarmapGraph).toHaveBeenCalledTimes(readsBefore + 1)
    expect(editLearningNode).toHaveBeenCalledWith('memory:memory:0:aaa111', 'moved', PIN_A)

    // Same profile name, other machine: the dialog and its state go, and the next read targets B.
    fireEvent.click(await screen.findByText('Home lab notes.'))
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    await act(async () => $apiRequestScope.set({ connectionId: 'gw-b', profile: 'default' }))
    await waitFor(() => expect(screen.queryByTestId('remembered-details')).toBeNull())

    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    await within(await screen.findByTestId('remembered-details')).findByText('Nothing saved yet.')
    expect(getStarmapGraph).toHaveBeenLastCalledWith({ connectionId: 'gw-b', profile: 'default' }, { fullMemory: true })
    expect(editLearningNode).toHaveBeenCalledTimes(1)
    expect(getLearningNode).not.toHaveBeenCalled()
    $apiRequestScope.set({ connectionId: null, profile: null })
  })

  it('refreshes an open Star Map of the edited owner after a save', async () => {
    let journeyReads = 0
    vi.mocked(getStarmapGraph).mockImplementation(async (scope, options) => {
      if (options?.fullMemory) {
        return ALPHA
      }

      journeyReads += 1

      return graph([card('memory', journeyReads > 1 ? 'Edited note' : 'Home lab notes.', 'x', 'a')])
    })
    vi.mocked(editLearningNode).mockResolvedValue({ message: '', ok: true })
    const unwatch = watchStarmapGraph()

    try {
      await waitFor(() => expect($starmapGraph.get()?.memory[0].title).toBe('Home lab notes.'))
      render(<MemoryLayersPanel provider="" />)
      fireEvent.click(screen.getByRole('button', { name: 'Search' }))
      fireEvent.click(await screen.findByText('Home lab notes.'))
      fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
      fireEvent.change(screen.getByRole('textbox', { name: 'Edit' }), { target: { value: 'edited' } })
      fireEvent.click(screen.getByRole('button', { name: 'Save' }))

      await waitFor(() => expect($starmapGraph.get()?.memory[0].title).toBe('Edited note'))
      expect(journeyReads).toBe(2)
    } finally {
      unwatch()
      resetStarmapGraph()
    }
  })

  it('skips the post-save reload when an initially untagged pin switches machine mid-save', async () => {
    let finishSave: (value: { message: string; ok: boolean }) => void = () => {}
    vi.mocked(getStarmapGraph).mockImplementation(async scope =>
      typeof scope === 'object' && !scope?.connectionId ? ALPHA : graph([])
    )
    vi.mocked(editLearningNode).mockImplementation(() => new Promise(resolve => (finishSave = resolve)))

    render(<MemoryLayersPanel provider="" />)
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    fireEvent.click(await screen.findByText('Home lab notes.'))
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit' }), { target: { value: 'moved' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    expect(editLearningNode).toHaveBeenCalledWith('memory:memory:0:aaa111', 'moved', {
      connectionId: null,
      profile: null
    })

    // The machine moves while the save is in flight; the save then settles before (and after)
    // the remount, and neither copy may read the new machine with the old scope's list.
    const reads = vi.mocked(getStarmapGraph).mock.calls.length
    $apiRequestScope.set({ connectionId: 'gw-b', profile: null })
    await act(async () => finishSave({ message: '', ok: true }))
    await waitFor(() => expect(screen.queryByTestId('remembered-details')).toBeNull())
    expect(getStarmapGraph).toHaveBeenCalledTimes(reads)
    $apiRequestScope.set({ connectionId: null, profile: null })
  })
})
