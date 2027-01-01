import { useCallback, useEffect, useState } from 'react'

import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { $tourActive } from '@/lib/tour/tour-active'
import { $appQuestion } from '@/store/app-question'

import type { AppQuestionEvent, AppQuestionReply } from '../../electron/app-question'

type Question = Required<AppQuestionEvent> & { isOpen: boolean }

const reply = (id: number, answer: AppQuestionReply) => window.hermesDesktop?.replyToAppQuestion?.(id, answer)

/**
 * Asks what the main process wants to know before a quit, a close or an update loses something
 * (electron/app-question.ts). It says "shown" only once the dialog is mounted and "gone" when it is not any
 * more, so a shell that is still starting or has crashed leaves the question to the native box.
 */
export function AppQuestionHost() {
  // Kept after the answer, so the dialog does not go blank while it fades out.
  const [question, setQuestion] = useState<null | Question>(null)
  const openId = question?.isOpen ? question.id : null

  const keep = useCallback((id: number) => {
    // After a confirm this comes second, and only the first answer counts.
    reply(id, 'keep')
    setQuestion(current => (current?.id === id ? { ...current, isOpen: false } : current))
  }, [])

  useEffect(
    () =>
      window.hermesDesktop?.onAppQuestion?.(({ id, prompt }) => {
        if (!prompt) {
          setQuestion(current => (current?.id === id ? { ...current, isOpen: false } : current))

          return
        }

        // Main asks again when the window seems to hang.
        if ($appQuestion.get()?.id === id) {
          reply(id, 'shown')

          return
        }

        // Nor does one that was just answered open again.
        setQuestion(current => (current?.id === id ? current : { id, isOpen: true, prompt }))
      }),
    []
  )

  useEffect(() => {
    if (openId === null) {
      return
    }

    // Nothing in the page can be above an element in full screen, such as a chat's video.
    if (document.fullscreenElement) {
      void document.exitFullscreen()
    }

    $appQuestion.set({ id: openId, keep: () => keep(openId) })
    reply(openId, 'shown')

    // A tour covers everything and takes every click, whenever it starts.
    const stopWatching = $tourActive.subscribe(isActive => {
      if (isActive) {
        void import('@/lib/tour/run-tour').then(({ stopTour }) => stopTour('app'))
      }
    })

    return () => {
      stopWatching()
      $appQuestion.set(null)
      reply(openId, 'gone')
    }
  }, [keep, openId])

  if (!question) {
    return null
  }

  const { id, isOpen, prompt } = question
  const [cancelLabel, confirmLabel] = prompt.buttons

  return (
    <ConfirmDialog
      cancelLabel={cancelLabel}
      confirmLabel={confirmLabel}
      description={prompt.detail}
      destructive
      dismissOnConfirm
      key={id}
      onClose={() => keep(id)}
      onConfirm={() => reply(id, 'confirm')}
      open={isOpen}
      overEverything
      safeDefault
      title={prompt.message}
    />
  )
}
