import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Download } from '@/lib/icons'
import { downloadGatewayFileWithFeedback } from '@/lib/media'

/** Saves the previewed gateway file to this computer. Offer it only where the file is not already
 *  on this computer (`shouldOfferRemoteFileDownload`). */
export function PreviewDownload({ path, sessionId }: { path: string; sessionId?: string }) {
  const { t } = useI18n()

  return (
    <Tip label={t.fileMenu.download}>
      <button
        aria-label={t.fileMenu.download}
        className="flex items-center gap-1 text-[0.625rem] font-bold text-muted-foreground underline-offset-4 transition-colors hover:text-foreground"
        onClick={() => void downloadGatewayFileWithFeedback(path, sessionId ? { sessionId } : undefined)}
        type="button"
      >
        <Download className="size-3" />
      </button>
    </Tip>
  )
}
