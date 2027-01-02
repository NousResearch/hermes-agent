import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

import { expect, it } from 'vitest'

import type { ComposerToken } from '../app/interfaces.js'
import { imageAttachments } from '../domain/attachments.js'
import { stageMediaPath } from '../lib/mediaAttachments.js'

// On the session authority a clip travels as its original FILE in prompt.submit `attachments`
// (the owner builds frames + soundtrack from it), exactly like a staged image.

it('stages a local clip into the profile image cache with its mime and keeps the caption', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'media-stage-'))
  const clip = join(dir, 'clip.mp4')

  await writeFile(clip, 'mp4 bytes')

  try {
    const staged = await stageMediaPath(`${clip} what happens?`, {} as never, { sid: 's', profileHome: dir } as never)

    expect(staged).toMatchObject({
      attached: true,
      kind: 'video',
      mime: 'video/mp4',
      name: 'clip.mp4',
      remainder: 'what happens?'
    })
    expect(dirname(staged.path)).toBe(join(dir, 'cache', 'images'))
    expect(await readFile(staged.path, 'utf8')).toBe('mp4 bytes')
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

it('a staged media chip rides prompt.submit attachments; a queued (mime-less) one does not', () => {
  const tokens: ComposerToken[] = [
    { kind: 'media', label: '[[ Video: clip.mp4 ]]', media: 'video', path: '/h/cache/images/a.mp4', mime: 'video/mp4' },
    { kind: 'media', label: '[[ Audio: b.wav ]]', media: 'audio', path: '/queued/b.wav' }
  ]

  expect(imageAttachments('[[ Video: clip.mp4 ]] [[ Audio: b.wav ]] hi', tokens)).toEqual([
    { path: '/h/cache/images/a.mp4', mime: 'video/mp4' }
  ])
  expect(imageAttachments('chip deleted', tokens)).toEqual([])
})

it("a remote owner's stream verdict wins: an audio-only .mp4 is staged as audio, not video", async () => {
  const dir = await mkdtemp(join(tmpdir(), 'media-stage-'))
  const clip = join(dir, 'voice.mp4')
  const saved = { cwd: process.env.HERMES_CWD, url: process.env.HERMES_TUI_GATEWAY_URL }

  await writeFile(clip, 'audio-only mp4 bytes')
  process.env.HERMES_TUI_GATEWAY_URL = 'ws://owner.invalid'
  process.env.HERMES_CWD = dir

  const gw = { request: async () => ({ attached: true, kind: 'audio', path: '/owner/media/voice.mp4' }) }

  try {
    const staged = await stageMediaPath(clip, gw as never, { sid: 's', profileHome: dir } as never)

    expect(staged).toMatchObject({ kind: 'audio', mime: 'audio/mp4', path: '/owner/media/voice.mp4' })
  } finally {
    for (const [key, value] of [
      ['HERMES_CWD', saved.cwd],
      ['HERMES_TUI_GATEWAY_URL', saved.url]
    ] as const) {
      value === undefined ? delete process.env[key] : (process.env[key] = value)
    }

    await rm(dir, { recursive: true, force: true })
  }
})
