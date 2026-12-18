import { describe, expect, it } from 'vitest'

import { createUploadStaging, STAGE_TTL_MS } from './preview-upload-staging'

function rig() {
  const files = new Map<string, Buffer>([['/picked/report.pdf', Buffer.from('%PDF-1.4 quarterly')]])
  let clock = 1_000
  const staging = createUploadStaging({
    now: () => clock,
    readFile: async file => {
      const bytes = files.get(file)

      if (!bytes) {
        throw new Error('ENOENT')
      }

      return bytes
    }
  })

  return { advance: (ms: number) => (clock += ms), files, staging }
}

async function approve(staging: ReturnType<typeof rig>['staging'], id: string, url: string) {
  const asked = await staging.prepare(id, url)
  expect(asked.status).toBe('consent')
  staging.answer((asked as { request: { token: string } }).request.token, true)
}

describe('preview upload staging', () => {
  it('sends an approved file only to the approved site, once', async () => {
    const { staging } = rig()
    const [file] = (await staging.stage(['/picked/report.pdf'])).staged
    expect(file).toMatchObject({ name: 'report.pdf', size: 18 })

    await approve(staging, file.id, 'https://forms.example/upload?x=1')
    const ready = await staging.prepare(file.id, 'https://forms.example/other')
    expect(ready).toMatchObject({ name: 'report.pdf', origin: 'https://forms.example', status: 'ready' })
    expect(Buffer.from((ready as { data: string }).data, 'base64').toString()).toBe('%PDF-1.4 quarterly')

    // The yes was spent on that transfer.
    expect((await staging.prepare(file.id, 'https://forms.example/')).status).toBe('consent')
  })

  it('asks again when the destination changes after approval', async () => {
    const { staging } = rig()
    const [file] = (await staging.stage(['/picked/report.pdf'])).staged

    await approve(staging, file.id, 'https://forms.example/')
    const elsewhere = await staging.prepare(file.id, 'https://forms.example.evil.test/')
    expect(elsewhere).toMatchObject({ request: { origin: 'https://forms.example.evil.test' }, status: 'consent' })
  })

  it('drops a file edited after approval instead of sending the new bytes', async () => {
    const { files, staging } = rig()
    const [file] = (await staging.stage(['/picked/report.pdf'])).staged

    await approve(staging, file.id, 'https://forms.example/')
    files.set('/picked/report.pdf', Buffer.from('%PDF-1.4 quarterlY'))
    expect(await staging.prepare(file.id, 'https://forms.example/')).toEqual({ name: 'report.pdf', status: 'changed' })
    expect(staging.list()).toEqual([])
  })

  it('knows only staged, unexpired ids and refuses non-web pages', async () => {
    const { advance, staging } = rig()
    const [file] = (await staging.stage(['/picked/report.pdf'])).staged

    expect((await staging.prepare('/picked/report.pdf', 'https://forms.example/')).status).toBe('unknown')
    expect((await staging.prepare(file.id, 'file:///etc/passwd')).status).toBe('bad-origin')
    staging.answer('forged-token', true)
    expect((await staging.prepare(file.id, 'https://forms.example/')).status).toBe('consent')

    advance(STAGE_TTL_MS + 1)
    expect((await staging.prepare(file.id, 'https://forms.example/')).status).toBe('unknown')
  })
})
