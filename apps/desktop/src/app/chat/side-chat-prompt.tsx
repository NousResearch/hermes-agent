import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Switch } from '@/components/ui/switch'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import { $sideChatPrompt, closeSideChatPrompt, requestSideChat } from '@/store/side-chat'

/**
 * The side chat's first question.
 *
 * A side chat has to be created with a message (a session that exists but has
 * never been asked anything is an empty pane), so the app asks for that message
 * HERE instead of opening the pane and waiting for it. A selection arrives
 * prefilled — that is the "ask about this" path from the transcript's context
 * menu.
 */
export function SideChatPrompt() {
  const { t } = useI18n()
  const copy = t.sideChat
  const { open, question } = useStore($sideChatPrompt)
  const [draft, setDraft] = useState(question)
  const [shareContext, setShareContext] = useState(true)

  // A new open (a fresh selection) replaces whatever the last one left behind.
  useEffect(() => {
    if (open) {
      setDraft(question)
      setShareContext(true)
    }
  }, [open, question])

  const submit = () => {
    const text = draft.trim()

    if (!text) {
      return
    }

    closeSideChatPrompt()
    requestSideChat({ question: text, shareContext })
  }

  return (
    <Dialog onOpenChange={next => (next ? undefined : closeSideChatPrompt())} open={open}>
      <DialogContent className="max-w-lg" data-slot="side-chat-prompt">
        <DialogHeader>
          <DialogTitle>{copy.title}</DialogTitle>
          <DialogDescription>{copy.description}</DialogDescription>
        </DialogHeader>

        <Textarea
          aria-label={copy.questionLabel}
          autoFocus
          className="min-h-24 resize-none"
          onChange={event => setDraft(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault()
              submit()
            }
          }}
          placeholder={copy.questionPlaceholder}
          value={draft}
        />

        <label className="flex items-center justify-between gap-4 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)">
          <span>{copy.shareContext}</span>
          <Switch checked={shareContext} onCheckedChange={setShareContext} size="xs" />
        </label>

        <DialogFooter>
          <Button onClick={closeSideChatPrompt} variant="ghost">
            {t.common.cancel}
          </Button>
          <Button disabled={!draft.trim()} onClick={submit}>
            {copy.start}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
