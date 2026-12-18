import { atom } from 'nanostores'

/** One "send this file to this site?" question, as the main process worded it. */
export interface PreviewUploadConsentRequest {
  name: string
  origin: string
  sha256: string
  size: number
  token: string
}

interface Pending extends PreviewUploadConsentRequest {
  resolve: (approved: boolean) => void
}

/** Unanswered questions remain until the person picks; the agent's call waits on the answer. */
export const $previewUploadConsentQueue = atom<Pending[]>([])

export function askPreviewUploadConsent(request: PreviewUploadConsentRequest): Promise<boolean> {
  return new Promise(resolve => {
    $previewUploadConsentQueue.set([...$previewUploadConsentQueue.get(), { ...request, resolve }])
  })
}

/** Only an explicit Upload approves; closing the dialog any other way declines. */
export function answerPreviewUploadConsent(token: string, approved: boolean) {
  const queue = $previewUploadConsentQueue.get()
  const entry = queue.find(item => item.token === token)

  $previewUploadConsentQueue.set(queue.filter(item => item.token !== token))
  entry?.resolve(approved)
}
