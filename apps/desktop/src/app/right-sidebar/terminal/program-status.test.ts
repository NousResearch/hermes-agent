import { describe, expect, it } from 'vitest'

import { applyProgramStatus, parseProgramStatus, type ProgramStatusRecord, summarizeProgramStatus } from './program-status'

const b64 = (text: string) => btoa(String.fromCharCode(...new TextEncoder().encode(text)))

describe('OSC 7501 program status', () => {
  it('parses reports to the spec and drops malformed ones whole', () => {
    expect(parseProgramStatus('?')).toEqual({ type: 'query' })
    expect(parseProgramStatus(`state=blocked:kind=permission:app=hermes:msg=${b64('Allow rm -rf build?')}`)).toEqual({
      id: '',
      record: { app: 'hermes', kind: 'permission', msg: 'Allow rm -rf build?', state: 'blocked' },
      type: 'set'
    })
    // kind only rides on blocked; progress only on working/blocked; unknown keys and bad pairs are ignored.
    expect(parseProgramStatus('state=done:kind=question:progress=40:junk:x=1')).toEqual({
      id: '',
      record: { state: 'done' },
      type: 'set'
    })
    expect(parseProgramStatus('state=clear:id=build')).toEqual({ id: 'build', type: 'clear' })

    for (const bad of [
      'kind=question', // no state
      'state=sleeping',
      'state=working:id=a//b',
      `state=working:id=${'a/'.repeat(8)}a`,
      `state=working:app=${'x'.repeat(33)}`,
      `state=done:msg=${b64('line\u0007bell')}`,
      `state=done:msg=${b64('x'.repeat(2049))}`,
      `state=done:msg=not*base64`
    ]) {
      expect(parseProgramStatus(bad), bad).toBeNull()
    }
  })

  it('keeps a record tree and paints the loudest record, hiding seen results', () => {
    const set = (id: string, record: ProgramStatusRecord) => ({ id, record, type: 'set' as const })
    let records = applyProgramStatus({}, set('', { app: 'deploy', state: 'working' }))
    records = applyProgramStatus(records, set('us', { progress: 40, state: 'working' }))
    records = applyProgramStatus(records, set('eu', { kind: 'permission', state: 'blocked' }))
    records = applyProgramStatus(records, set('builder', { state: 'error' }))

    // blocked outranks error and working; a child without app takes its parent's.
    expect(summarizeProgramStatus({ records, unseen: true })).toMatchObject({ app: 'deploy', state: 'blocked' })

    // clear with an id takes that record and its subtree only (`eu` here, not `builder`).
    records = applyProgramStatus(records, { id: 'eu', type: 'clear' })
    expect(summarizeProgramStatus({ records, unseen: true })?.state).toBe('error')
    // A result the user already looked at falls away; running work still shows.
    expect(summarizeProgramStatus({ records, unseen: false })?.state).toBe('working')

    records = applyProgramStatus(records, { id: '', type: 'clear' })
    expect(records).toEqual({})
    expect(summarizeProgramStatus({ records: { '': { state: 'idle' } }, unseen: true })).toBeNull()
  })
})
