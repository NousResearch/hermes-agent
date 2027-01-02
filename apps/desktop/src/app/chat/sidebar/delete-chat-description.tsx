import { useEffect, useState } from 'react'

import { useI18n } from '@/i18n'
import { chatPagesUnsaved } from '@/store/preview-chat-delete'

interface DeleteChatDescriptionProps {
  sessionId: string
  text: string
}

/** What "Delete chat?" says, and that a page of the chat holds something unsaved. */
export function DeleteChatDescription({ sessionId, text }: DeleteChatDescriptionProps) {
  const { t } = useI18n()
  const [isUnsaved, setIsUnsaved] = useState(false)

  useEffect(() => {
    let isShown = true
    void chatPagesUnsaved(sessionId)?.then(unsaved => isShown && setIsUnsaved(unsaved))

    return () => {
      isShown = false
    }
  }, [sessionId])

  return (
    <>
      {text}
      {isUnsaved && ` ${t.preview.web.leaveAsk.chat}`}
    </>
  )
}
