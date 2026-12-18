import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { ShieldLock } from '@/lib/icons'
import { $previewUploadConsentQueue, answerPreviewUploadConsent } from '@/store/preview-upload-consent'

function formatSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`
  }

  return bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

/**
 * Asks the person before a staged file goes to a site from the in-app Browser. One question per
 * (file bytes, site); "Upload" is the only yes, every other way of closing declines.
 */
export function PreviewUploadConsentDialog() {
  const { t } = useI18n()
  const copy = t.preview.uploads
  const request = useStore($previewUploadConsentQueue)[0]

  if (!request) {
    return null
  }

  return (
    <Dialog
      key={request.token}
      onOpenChange={open => {
        if (!open) {
          answerPreviewUploadConsent(request.token, false)
        }
      }}
      open
    >
      <DialogContent className="max-w-md" data-testid="preview-upload-consent" showCloseButton={false}>
        <DialogHeader>
          <DialogTitle icon={ShieldLock}>{copy.consentTitle}</DialogTitle>
          <DialogDescription>
            {copy.consentBody(request.name, formatSize(request.size), request.origin)}
          </DialogDescription>
        </DialogHeader>

        <div className="grid gap-2 text-[length:var(--conversation-caption-font-size)]">
          <code className="w-fit rounded bg-(--ui-bg-tertiary) px-1.5 py-0.5 text-foreground">{request.origin}</code>
          <p className="text-(--ui-text-tertiary)">{copy.consentFingerprint(request.sha256.slice(0, 16))}</p>
          <p className="text-(--ui-text-secondary)">{copy.consentNote}</p>
        </div>

        <DialogFooter>
          <Button onClick={() => answerPreviewUploadConsent(request.token, false)} type="button" variant="ghost">
            {copy.dontUpload}
          </Button>
          <Button onClick={() => answerPreviewUploadConsent(request.token, true)} type="button">
            {copy.upload}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
