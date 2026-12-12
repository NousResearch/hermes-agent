import { describe, expect, it } from 'vitest'

import { applyCompletion, completionToApplyOnSubmit } from './slash-input'

describe('applyCompletion', () => {
  it('replaces from compReplace and drops the leading slash from the row', () => {
    // The gateway's slash completer returns bare command names with
    // replace_from = 1 (after the leading "/").
    expect(applyCompletion('/ex', 'exit', 1)).toBe('/exit')
  })

  it('keeps the leading slash when the row carries one and input does not', () => {
    expect(applyCompletion('ex', '/exit', 0)).toBe('/exit')
  })

  it('replaces an argument token after a space (subcommand completion)', () => {
    expect(applyCompletion('/cron ad', 'add', 6)).toBe('/cron add')
  })

  it('applies an inline skill pick without disturbing the prose in front of it', () => {
    // The gateway returns bare names for `complete.slash`; a mid-message
    // reference replaces from just after its own `/`, so "please run " stays.
    expect(applyCompletion('please run /cle', 'clean', 12)).toBe('please run /clean')
  })

  it('drops the row slash based on the character before the replace point, not the input start', () => {
    // Widget-app rows carry a leading slash. Mid-message the input does NOT
    // start with `/`, so a start-anchored check would double it up.
    expect(applyCompletion('please run /cle', '/clean', 12)).toBe('please run /clean')
  })
})

describe('completionToApplyOnSubmit', () => {
  it('accepts a completion that finishes a partial command name', () => {
    // "/ex" -> "/exit": a real token change, so Enter accepts it.
    expect(completionToApplyOnSubmit('/ex', 'exit', 1)).toBe('/exit')
  })

  it('does NOT swallow Enter when the completion only adds a trailing space', () => {
    // This is the bug: once "/exit" is fully typed, the gateway returns the
    // command with a trailing space ("exit ") so the classic-CLI dropdown
    // stays open. In the TUI that must NOT eat the Enter — the command is
    // already complete, so Enter should submit.
    expect(completionToApplyOnSubmit('/exit', 'exit ', 1)).toBeNull()
  })

  it('does not swallow Enter when applying the row is a no-op', () => {
    expect(completionToApplyOnSubmit('/exit', 'exit', 1)).toBeNull()
  })

  it('still accepts a real argument completion (no trailing-space false positive)', () => {
    expect(completionToApplyOnSubmit('/cron ad', 'add', 6)).toBe('/cron add')
  })

  it('submits (no accept) once an argument is fully typed and only a space is added', () => {
    expect(completionToApplyOnSubmit('/cron add', 'add ', 6)).toBeNull()
  })

  it("submits a fully typed TUI-local command instead of the gateway's fuzzy top hit", () => {
    const local = (name: string) => name === 'connectors'

    expect(completionToApplyOnSubmit('/connectors', '/login', 1, local)).toBeNull()
    expect(completionToApplyOnSubmit('/conn', '/connectors', 1, local)).toBe('/connectors')
  })

  it('returns null when there is no row text', () => {
    expect(completionToApplyOnSubmit('/exit', undefined, 1)).toBeNull()
    expect(completionToApplyOnSubmit('/exit', '', 1)).toBeNull()
  })

  it('submits free-text arguments for mixed and text commands unless explicitly arrowed', () => {
    expect(
      completionToApplyOnSubmit('/goal stat', 'status', 6, () => false, {
        activeExplicit: false,
        argumentMode: 'mixed'
      })
    ).toBeNull()
    expect(
      completionToApplyOnSubmit('/goal stat', 'status', 6, () => false, {
        activeExplicit: true,
        argumentMode: 'mixed'
      })
    ).toBe('/goal status')
    expect(
      completionToApplyOnSubmit('/note hel', 'hello', 6, () => false, {
        activeExplicit: false,
        argumentMode: 'text'
      })
    ).toBeNull()
  })

  it('does not rewrite an exact subcommand into a longer prefix sibling unless explicitly arrowed', () => {
    // New backend keeps exact `status` first -> applying it is a no-op -> submits as typed.
    expect(
      completionToApplyOnSubmit('/gw status', 'status', 4, () => false, {
        activeExplicit: false,
        argumentMode: 'options',
        isExactSubcommand: true
      })
    ).toBeNull()
    // Older backend dropped `status` and returned only `status-all` -> isExactSubcommand protects it.
    expect(
      completionToApplyOnSubmit('/gw status', 'status-all', 4, () => false, {
        activeExplicit: false,
        argumentMode: 'options',
        isExactSubcommand: true
      })
    ).toBeNull()
    // Deliberate arrow pick still accepts the longer sibling.
    expect(
      completionToApplyOnSubmit('/gw status', 'status-all', 4, () => false, {
        activeExplicit: true,
        argumentMode: 'options',
        isExactSubcommand: true
      })
    ).toBe('/gw status-all')
  })

  it('still accepts inline /skill completions inside mixed and text slash commands', () => {
    expect(
      completionToApplyOnSubmit('/goal refactor with /cle', 'clean', 21, () => false, {
        activeExplicit: false,
        argumentMode: 'mixed'
      })
    ).toBe('/goal refactor with /clean')
    expect(
      completionToApplyOnSubmit('/review check /cle', 'clean', 15, () => false, {
        activeExplicit: false,
        argumentMode: 'text'
      })
    ).toBe('/review check /clean')
    // Path arguments like `/a/b` are NOT inline `/skill` triggers, so mixed/text mode keeps them intact.
    expect(
      completionToApplyOnSubmit('/goal /a/b', 'bar', 9, () => false, {
        activeExplicit: false,
        argumentMode: 'mixed'
      })
    ).toBeNull()
    expect(
      completionToApplyOnSubmit('/goal /a/b', '/a/bar', 6, () => false, {
        activeExplicit: false,
        argumentMode: 'mixed'
      })
    ).toBeNull()
  })
})
