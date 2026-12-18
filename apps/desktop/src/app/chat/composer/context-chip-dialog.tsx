import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import { AppWindow } from '@/lib/icons'
import type { ComposerAttachment } from '@/store/composer'
import { mcpAppContextRefText } from '@/store/mcp-app-panel'

/** Edit the text a `context` chip will send. Saving empty text removes the chip. */
export function ContextChipDialog({
  attachment,
  onOpenChange,
  onRemove,
  onSave,
  open
}: {
  attachment: ComposerAttachment
  onOpenChange: (open: boolean) => void
  onRemove?: (id: string) => void
  onSave: (next: ComposerAttachment) => void
  open: boolean
}) {
  const { t } = useI18n()
  const [value, setValue] = useState(attachment.detail ?? '')

  useEffect(() => {
    if (open) {
      setValue(attachment.detail ?? '')
    }
  }, [attachment.detail, open])

  const save = () => {
    const text = value.trim()

    if (!text) {
      onRemove?.(attachment.id)
    } else {
      onSave({ ...attachment, detail: text, refText: mcpAppContextRefText(attachment.label, text) })
    }

    onOpenChange(false)
  }

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="max-w-lg" data-slot="context-chip-dialog">
        <DialogHeader>
          <DialogTitle icon={AppWindow}>{t.assistant.tool.mcpAppContextEditTitle(attachment.label)}</DialogTitle>
        </DialogHeader>
        <Textarea
          className="min-h-40 font-mono text-xs"
          data-slot="context-chip-text"
          onChange={event => setValue(event.target.value)}
          value={value}
        />
        <DialogFooter>
          <Button onClick={() => onOpenChange(false)} type="button" variant="ghost">
            {t.common.cancel}
          </Button>
          <Button data-slot="context-chip-save" onClick={save} type="button">
            {t.common.save}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
