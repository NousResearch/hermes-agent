import { SerializeAddon } from '@xterm/addon-serialize'
import { Terminal } from '@xterm/xterm'
import { describe, expect, it } from 'vitest'

import { parseOscCwd } from './cwd-tracking'
import { createReviveHistory } from './revive-history'
import { cleanReviveSnapshot, isIdlePromptOnly, REVIVE_SERIALIZE_OPTIONS } from './revive-snapshot'

// A default-PowerShell idle prompt: no blank-line separator before it.
const PS_PROMPT = 'PS C:\\Users\\Aleksandr>'

describe('isIdlePromptOnly', () => {
  it('is true for an empty or whitespace-only buffer', () => {
    expect(isIdlePromptOnly('')).toBe(true)
    expect(isIdlePromptOnly('\r\n  \r\n')).toBe(true)
  })

  it('is true for a lone prompt line', () => {
    expect(isIdlePromptOnly(PS_PROMPT)).toBe(true)
  })

  it('is true for a buffer that is only repeated identical prompts (accumulation)', () => {
    expect(isIdlePromptOnly([PS_PROMPT, PS_PROMPT, PS_PROMPT].join('\r\n'))).toBe(true)
  })

  it('ignores blank gaps between repeated prompts (the "gapped" variant)', () => {
    expect(isIdlePromptOnly([PS_PROMPT, '', '', PS_PROMPT].join('\r\n'))).toBe(true)
  })

  it('is false when the buffer holds a real command and output', () => {
    expect(isIdlePromptOnly([PS_PROMPT, 'cd project', 'PS C:\\Users\\Aleksandr\\project>'].join('\r\n'))).toBe(false)
  })

  it('is false when two different prompts are present (cwd actually changed)', () => {
    expect(isIdlePromptOnly([PS_PROMPT, 'PS C:\\Users\\Aleksandr\\project>'].join('\r\n'))).toBe(false)
  })
})

describe('cleanReviveSnapshot', () => {
  it('drops a spaced trailing prompt block after a blank separator (starship)', () => {
    const snapshot = ['echo hi', 'hi', '', PS_PROMPT].join('\r\n')

    expect(cleanReviveSnapshot(snapshot)).toBe('echo hi\r\nhi')
  })

  it('drops a multi-line prompt block after a blank separator (powerline)', () => {
    const snapshot = ['work', '', '┌─ user@host ~/project', '└─$'].join('\r\n')

    expect(cleanReviveSnapshot(snapshot)).toBe('work')
  })

  it('drops a single-line trailing prompt with no preceding blank line (PowerShell)', () => {
    // Default PowerShell prints no blank line before its prompt; the fresh shell
    // reprints it on boot, so the redundant idle prompt must be trimmed here.
    const snapshot = ['echo hi', 'hi', PS_PROMPT].join('\r\n')

    expect(cleanReviveSnapshot(snapshot)).toBe('echo hi\r\nhi')
  })

  it('reduces a lone prompt to an empty buffer', () => {
    expect(cleanReviveSnapshot(PS_PROMPT)).toBe('')
    expect(cleanReviveSnapshot([PS_PROMPT, '', ''].join('\r\n'))).toBe('')
  })

  it('returns empty for a blank-only buffer without throwing', () => {
    expect(cleanReviveSnapshot('')).toBe('')
    expect(cleanReviveSnapshot('\r\n  \r\n')).toBe('')
  })
})

const writeAll = (term: Terminal, data: string) => new Promise<void>(resolve => term.write(data, resolve))

describe('relaunch restore of a tab quit while a full-screen program ran', () => {
  it('replays the main-screen history into the new shell, not the dead program or its input modes', async () => {
    const before = new Terminal({ allowProposedApi: true, cols: 80, rows: 24 })
    const serializer = new SerializeAddon()

    before.loadAddon(serializer)
    await writeAll(before, 'user@host:~$ ls\r\nnotes.md  src\r\nuser@host:~$ vim notes.md\r\n')
    // vim: alternate screen, mouse + bracketed paste + cursor keys on, then the app quits.
    await writeAll(
      before,
      '\x1b[?1049h\x1b[H\x1b[2J# notes\r\n' + '~\r\n'.repeat(21) + '\x1b[?1000h\x1b[?1006h\x1b[?2004h\x1b[?1h'
    )

    const saved = cleanReviveSnapshot(serializer.serialize(REVIVE_SERIALIZE_OPTIONS))
    const after = new Terminal({ allowProposedApi: true, cols: 80, rows: 24 })

    await writeAll(after, `${saved}\r\nuser@host:~$ `)

    const rows = Array.from({ length: after.buffer.active.length }, (_, i) =>
      after.buffer.active.getLine(i)?.translateToString(true)
    )

    expect(after.buffer.active.type).toBe('normal')
    expect(after.modes.mouseTrackingMode).toBe('none')
    expect(after.modes.bracketedPasteMode).toBe(false)
    expect(after.modes.applicationCursorKeysMode).toBe(false)
    expect(rows).toContain('notes.md  src')
    expect(rows).not.toContain('~')
    before.dispose()
    after.dispose()
  })

  it('shows the history of a snapshot an older version saved with the full-screen view in it', async () => {
    const before = new Terminal({ allowProposedApi: true, cols: 80, rows: 24 })
    const serializer = new SerializeAddon()

    before.loadAddon(serializer)
    await writeAll(before, 'user@host:~$ ls\r\nnotes.md  src\r\nuser@host:~$ vim notes.md\r\n')
    await writeAll(before, '\x1b[?1049h\x1b[H\x1b[2J# notes\r\n' + '~\r\n'.repeat(21) + '\x1b[?1000h')

    const saved = cleanReviveSnapshot(serializer.serialize({ scrollback: 200 }))
    const after = new Terminal({ allowProposedApi: true, cols: 80, rows: 24 })
    const history = createReviveHistory(after, saved, () => false)

    history.restore()
    await history.ready

    const rows = Array.from({ length: after.buffer.active.length }, (_, i) =>
      after.buffer.active.getLine(i)?.translateToString(true)
    )

    expect(after.buffer.active.type).toBe('normal')
    expect(rows).toContain('notes.md  src')
    expect(rows).not.toContain('~')
    before.dispose()
    after.dispose()
  })
})

describe('parseOscCwd', () => {
  it('parses an OSC 7 file URI and percent-decodes it', () => {
    expect(parseOscCwd(7, 'file://host/Users/al/my%20project')).toBe('/Users/al/my project')
  })

  it('strips the leading slash from a Windows OSC 7 file URI', () => {
    expect(parseOscCwd(7, 'file:///C:/Users/Aleksandr/project')).toBe('C:/Users/Aleksandr/project')
  })

  it('ignores non-file OSC 7 payloads', () => {
    expect(parseOscCwd(7, 'https://example.com')).toBeNull()
    expect(parseOscCwd(7, '')).toBeNull()
  })

  it('parses an OSC 9;9 cwd payload and unquotes it', () => {
    expect(parseOscCwd(9, '9;"C:\\Users\\Aleksandr"')).toBe('C:\\Users\\Aleksandr')
    expect(parseOscCwd(9, '9;/home/al/src')).toBe('/home/al/src')
  })

  it('ignores OSC 9 sub-commands other than 9;<path> (e.g. progress)', () => {
    expect(parseOscCwd(9, '4;3')).toBeNull()
    expect(parseOscCwd(9, 'some notification')).toBeNull()
  })
})
