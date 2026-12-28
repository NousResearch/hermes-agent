import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import { createMachineNotes } from './machine-notes'

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-notes-'))
const file = path.join(root, 'gateway-connection-notes.json')
const box = { id: 'box', kind: 'ssh' }

afterEach(() => fs.rmSync(file, { force: true }))

describe('machine notes', () => {
  it('edits the description beside facts Python measured, and leaves both on an edit that carries none', () => {
    const facts = { cores: 20, os: 'Linux' }

    fs.writeFileSync(file, JSON.stringify({ machines: { box: { facts, target: 'me@box:22' } }, version: 1 }))
    const notes = createMachineNotes(root)

    notes.saved({ description: ' night\n builds ', id: 'box' }, box)
    notes.saved({ id: 'box' }, box)
    expect(notes.of(box)).toEqual({ description: 'night builds' })
    expect(JSON.parse(fs.readFileSync(file, 'utf8')).machines.box).toEqual({
      description: 'night builds',
      facts,
      target: 'me@box:22'
    })

    notes.saved({ description: '', id: 'box' }, box)
    expect(notes.of(box)).toEqual({})
  })

  it('starts a new machine under a recycled name with no note, and lists machines when the file is broken', () => {
    const notes = createMachineNotes(root)

    notes.saved({ description: 'old' }, box)
    notes.saved({}, box)
    expect(notes.of(box)).toEqual({})
    notes.saved({ description: 'kept', id: 'box' }, box)
    notes.removed('box')
    expect(notes.of(box)).toEqual({})
    fs.writeFileSync(file, '{')
    expect(notes.of(box)).toEqual({})
  })
})
