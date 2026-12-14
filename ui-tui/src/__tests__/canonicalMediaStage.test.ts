import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { expect, it } from 'vitest'

import type { ComposerToken } from '../app/interfaces.js'
import { imageAttachments } from '../domain/attachments.js'
import { stageMediaPath } from '../lib/mediaAttachments.js'

// On the session authority a clip travels as its original FILE in prompt.submit `attachments`
// (the owner builds frames + soundtrack from it), exactly like a staged image.

it('stages a local clip into the profile image cache with its mime and keeps the caption', async () => {
  const dir = await mkdtemp(join(process.env.TMPDIR ?? '.', 'media-stage-'))
  const clip = join(dir, 'clip.mp4')

  await writeFile(clip, 'mp4 bytes')

  try {
    const staged = await stageMediaPath(`${clip} what happens?`, {} as never, { sid: 's', profileHome: dir } as never)

    expect(staged).toMatchObject({ attached: true, kind: 'video', mime: 'video/mp4', name: 'clip.mp4', remainder: 'what happens?' })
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
