import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { describe, expect, it } from 'vitest'

import { LAUNCH_DRAFT_MAX_BYTES, parseLaunchDraftArgs, readLaunchDraft } from './launch-draft'
import { handleSecondInstance } from './main-window-lifecycle'

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), 'launch-draft-'))

describe('launch draft argv', () => {
  it('reads a capped local draft literally and refuses flags carried beside a URL', () => {
    const dir = tmp()
    const text = "main.c:3: error: expected ';' before '}' token\n  /help $(rm -rf ~) `x` <b>&amp; @file:secret.txt"
    fs.writeFileSync(path.join(dir, 'err.txt'), text)

    const args = parseLaunchDraftArgs(['Hermes', '--draft-file', 'err.txt', '--draft-source=My Editor'])
    expect(readLaunchDraft(args!, dir)).toEqual({ ok: true, source: 'My Editor', text })

    // A deep link on the same command line can never carry a draft.
    expect(parseLaunchDraftArgs(['Hermes', 'hermes://open/x', '--draft-file=/etc/hosts'])).toBeNull()

    fs.writeFileSync(path.join(dir, 'big.txt'), 'x'.repeat(LAUNCH_DRAFT_MAX_BYTES + 1))
    expect(readLaunchDraft({ file: 'big.txt', source: null }, dir)).toMatchObject({
      ok: false,
      reason: 'too-large',
      source: 'big.txt'
    })
  })

  it('a relaunch with --draft-file delivers the draft to the running app', () => {
    const seen: string[][] = []

    handleSecondInstance(['Hermes', '--draft-file=/x/err.txt'], {
      mainWindow: { isDestroyed: () => false },
      launchGuard: null,
      deepLinkSchemes: ['hermes'],
      handleDeepLink: () => {},
      handleLaunchDraft: argv => {
        seen.push([...argv])

        return true
      },
      createWindow: () => {},
      focusWindow: () => {},
      log: () => {}
    })

    expect(seen).toEqual([['Hermes', '--draft-file=/x/err.txt']])
  })
})
