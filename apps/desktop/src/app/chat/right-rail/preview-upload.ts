import type { PreviewActAction, PreviewActResult } from '@/lib/preview-act/act-in-page'

import type { PreviewScriptRunner } from './preview-script-runner'

type Upload = NonNullable<PreviewActAction['upload']>

// Serialized into the guest. Keep this self-contained. Check the destination
// before decoding, even if the document changed since the preflight.
function inPage({ url, selector, name, mime, data }: Upload): boolean {
  if (window.location.href !== url || window.location.protocol !== 'https:') {
    return false
  }
  const targets = document.querySelectorAll(selector)
  const input = targets[0]
  if (
    targets.length !== 1 ||
    !(input instanceof HTMLInputElement) ||
    input.type !== 'file' ||
    input.matches(':disabled') ||
    input.webkitdirectory ||
    input.files?.length
  ) {
    return false
  }
  const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0))
  const transfer = new DataTransfer()
  const file = new File([bytes], name, { type: mime })
  transfer.items.add(file)
  input.files = transfer.files
  if (input.files?.item(0) !== file) {
    return false
  }
  input.dispatchEvent(new Event('input', { bubbles: true, composed: true }))
  input.dispatchEvent(new Event('change', { bubbles: true }))
  return true
}

export async function attachUpload(
  upload: Upload | undefined,
  run: PreviewScriptRunner,
  current: () => boolean
): Promise<PreviewActResult> {
  const refused = {
    success: false as const,
    error: 'Upload not confirmed. Check the configured page and empty file input before retrying.'
  }
  try {
    if (
      !upload ||
      !current() ||
      !upload.url.startsWith('https://') ||
      !upload.data ||
      (await run('window.location.href')) !== upload.url ||
      !current()
    ) {
      return refused
    }
    const attached = await run(`(${inPage.toString()})(${JSON.stringify(upload)})`)
    if (attached === true && current()) {
      return { success: true, acted: 'File selected. Check the page for upload status.' }
    }
  } catch {
    // A guest exception can include source (and therefore attachment data).
  }
  return refused
}
