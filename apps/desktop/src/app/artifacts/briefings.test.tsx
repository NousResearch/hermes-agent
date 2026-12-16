import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo, SessionMessage } from '@/types/hermes'

import { type ArtifactRecord, loadArtifactsForSessions } from './artifact-utils'
import { briefingLastOpened, recordBriefingOpened, resolveBriefingSeries } from './briefings'
import { BriefingsStrip } from './briefings-strip'
import { codeRunResult } from './code-run-test-utils'

const day = (n: number) => 1_781_000_000 + n * 86_400

const tool = (n: number, payload: unknown, tool_name = 'execute_code') =>
  ({
    role: 'tool',
    tool_name,
    content:
      tool_name === 'execute_code'
        ? codeRunResult(JSON.stringify(payload), n === 3 ? 'error' : 'success')
        : JSON.stringify(payload),
    timestamp: day(n)
  }) as unknown as SessionMessage

// Three runs of a morning briefing in separate chats, then a failed run and an unrelated newer file.
const sessions = [
  { id: 'mon', profile: 'work', title: 'Briefing Mon' },
  { id: 'tue', profile: 'work', title: 'Briefing Tue' },
  { id: 'wed', profile: 'work', title: 'Briefing Wed (failed)' },
  { id: 'thu', profile: 'work', title: 'Unrelated' },
  { id: 'other', profile: 'home', title: 'Home briefing' }
] as unknown as SessionInfo[]

const transcripts: Record<string, SessionMessage[]> = {
  mon: [tool(1, { path: '/r/brief-1.md', report: { series: 'Morning brief' } })],
  tue: [tool(2, { path: '/r/brief-2.md', report: { series: 'Morning brief', supersedes: '/r/brief-1.md' } })],
  wed: [
    tool(3, {
      path: '/r/brief-3.md',
      report: { series: 'Morning brief', supersedes: '/r/brief-2.md', status: 'failed' }
    })
  ],
  thu: [tool(4, { output_path: '/r/notes.md', success: true }, 'write_file')],
  other: [tool(5, { path: '/h/brief.md', report: { series: 'Morning brief' } })]
}

async function indexed(): Promise<ArtifactRecord[]> {
  // The page's own loader over transcript pages, as the Artifacts view calls it.
  const { artifacts } = await loadArtifactsForSessions(sessions, async session => ({
    messages: transcripts[session.id] ?? [],
    pagination: null as never
  }))

  return artifacts
}

afterEach(() => {
  window.localStorage.clear()
})

describe('briefing series', () => {
  it('keeps the last good issue current over a later failed run and a newer unrelated file', async () => {
    const records = await indexed()
    const series = resolveBriefingSeries(records)
    const work = series.find(entry => entry.profile === 'work')!

    expect(series.map(entry => entry.profile).sort()).toEqual(['home', 'work'])
    expect(work.current.value).toBe('/r/brief-2.md')
    expect(work.previous.map(edition => edition.value)).toEqual(['/r/brief-1.md'])
    expect(records.find(record => record.value === '/r/notes.md')?.report).toBeUndefined()
  })

  it('tracks last opened per profile and offers the predecessor when the current edition is gone', async () => {
    const records = await indexed()
    const onOpen = vi.fn()
    const available = async (record: ArtifactRecord) => record.value !== '/r/brief-2.md'

    render(<BriefingsStrip artifacts={records} available={available} onOpen={onOpen} />)

    // One card per profile's series: the home profile's edition never joins the work series.
    expect(await screen.findAllByText('Morning brief')).toHaveLength(2)

    fireEvent.click(screen.getByRole('button', { name: /brief-2\.md/ }))

    await screen.findByText('This edition is no longer available.')
    expect(onOpen).not.toHaveBeenCalled()

    fireEvent.click(screen.getByText('Open previous edition'))
    await waitFor(() => expect(onOpen).toHaveBeenCalledWith(expect.objectContaining({ value: '/r/brief-1.md' })))

    expect(briefingLastOpened('work', 'Morning brief')?.id).toBe(onOpen.mock.calls[0]![0].id)
    expect(briefingLastOpened('home', 'Morning brief')).toBeNull()
  })

  it('keeps machines separate and follows history through a failed rewrite', async () => {
    const records = await indexed()
    const a = records.find(r => r.value === '/r/brief-1.md')!
    const b = records.find(r => r.value === '/r/brief-2.md')!
    const failed = { ...b, timestamp: day(3) * 1000, report: { ...b.report!, failed: true, declaredAt: day(3) * 1000 } }
    const mention = { ...b, timestamp: day(9) * 1000, report: { ...b.report!, declaredAt: day(2) * 1000 } }
    const c = {
      ...a,
      value: '/r/4.md',
      timestamp: day(4) * 1000,
      report: { series: 'Morning brief', supersedes: b.value }
    }
    expect(resolveBriefingSeries([a, b, failed, mention])[0]?.current.value).toBe(a.value)
    expect(resolveBriefingSeries([a, failed, c])[0]?.previous.map(r => r.value)).toEqual([a.value])
    const remote = { ...a, connectionId: 'studio' }
    expect(resolveBriefingSeries([a, remote])).toHaveLength(2)
    recordBriefingOpened('work', 'Morning brief', remote)
    expect(briefingLastOpened('work', 'Morning brief', 'studio')?.id).toBe(a.id)
    expect(briefingLastOpened('work', 'Morning brief')).toBeNull()
  })

  it('caps stored series per profile', () => {
    for (let index = 0; index < 120; index += 1) {
      recordBriefingOpened('p', `s${index}`, { id: `r${index}` }, index)
    }

    expect(briefingLastOpened('p', 's119')?.id).toBe('r119')
    expect(briefingLastOpened('p', 's0')).toBeNull()
  })
})
