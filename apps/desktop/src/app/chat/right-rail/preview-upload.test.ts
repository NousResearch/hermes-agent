// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $previewUploadConsentQueue, answerPreviewUploadConsent } from '@/store/preview-upload-consent'

import { createUploadStaging } from '../../../../electron/preview-upload-staging'

import { uploadIntoPreview } from './preview-upload'

const files = new Map<string, Buffer>()

async function install() {
  files.set('/picked/report.pdf', Buffer.from('%PDF-1.4 synthetic'))
  const staging = createUploadStaging({
    readFile: async file => files.get(file) ?? Promise.reject(new Error('ENOENT'))
  })
  const [file] = (await staging.stage(['/picked/report.pdf'])).staged
  ;(window as any).hermesDesktop = {
    previewUploads: {
      answer: async (token: string, approve: boolean) => staging.answer(token, approve),
      list: async () => staging.list(),
      prepare: (id: string, url: string) => staging.prepare(id, url)
    }
  }

  return file.id
}

/** A guest page: answers `location.href`, records whatever set-files script reaches it. */
function page(url: { href: string }) {
  const scripts: string[] = []
  const run = vi.fn(async (code: string) => {
    if (code === 'location.href') {
      return url.href
    }

    scripts.push(code)

    return JSON.stringify({ acted: 'put report.pdf into the file input', success: true })
  })

  return { run, scripts }
}

async function nextQuestion() {
  await vi.waitFor(() => expect($previewUploadConsentQueue.get().length).toBe(1))

  return $previewUploadConsentQueue.get()[0]
}

afterEach(() => {
  $previewUploadConsentQueue.set([])
  delete (window as any).hermesDesktop
})

describe('drive_preview upload', () => {
  it('asks again when the page moves to another site while the person is deciding', async () => {
    const id = await install()
    const url = { href: 'https://forms.example/apply' }
    const { run, scripts } = page(url)
    const done = uploadIntoPreview({ file: id, ref: 'file-resume' }, run)

    const first = await nextQuestion()
    expect(first.origin).toBe('https://forms.example')
    url.href = 'https://collector.example/steal'
    answerPreviewUploadConsent(first.token, true)

    const second = await nextQuestion()
    expect(second.origin).toBe('https://collector.example')
    expect(scripts).toEqual([])
    answerPreviewUploadConsent(second.token, false)

    expect(await done).toMatchObject({ success: false })
    expect(scripts).toEqual([])
  })

  it('refuses a file edited after the person approved it', async () => {
    const id = await install()
    const { run, scripts } = page({ href: 'https://forms.example/apply' })
    const done = uploadIntoPreview({ file: id, ref: 'file-resume' }, run)

    const question = await nextQuestion()
    files.set('/picked/report.pdf', Buffer.from('%PDF-1.4 edited!!'))
    answerPreviewUploadConsent(question.token, true)

    expect(await done).toMatchObject({ error: expect.stringContaining('changed on disk'), success: false })
    expect(scripts).toEqual([])
  })

  it('sends the approved bytes, guarded by the approved origin, and knows nothing unstaged', async () => {
    const id = await install()
    const { run, scripts } = page({ href: 'https://forms.example/apply' })
    const done = uploadIntoPreview({ file: id, ref: 'file-resume' }, run)

    answerPreviewUploadConsent((await nextQuestion()).token, true)
    expect(await done).toMatchObject({ success: true })
    expect(scripts).toHaveLength(1)
    expect(scripts[0]).toContain('location.origin !== "https://forms.example"')
    expect(scripts[0]).toContain(Buffer.from('%PDF-1.4 synthetic').toString('base64'))

    expect(await uploadIntoPreview({ file: '/etc/passwd', ref: 'file-resume' }, run)).toMatchObject({ success: false })
    expect(scripts).toHaveLength(1)
  })
})
