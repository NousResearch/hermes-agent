import { useEffect, useRef, useState } from 'react'

import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { $tourActive } from '@/lib/tour/tour-active'
import { $isAppQuestionOpen } from '@/store/app-question'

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

  useEffect(
    () =>
      window.hermesDesktop?.onAppQuestion?.(({ id, prompt }) => {
        if (!prompt) {
          setQuestion(current => (current?.id === id ? { ...current, isOpen: false } : current))

          return
        }

        setQuestion({ id, isOpen: true, prompt })
      }),
    []
  )

  useEffect(() => {
    if (openId === null) {
      return
    }

    $isAppQuestionOpen.set(true)
    reply(openId, 'shown')

    // A tour covers everything and takes every click, whenever it starts.
    const stopWatching = $tourActive.subscribe(isActive => {
      if (isActive) {
        void import('@/lib/tour/run-tour').then(({ stopTour }) => stopTour('app'))
      }
    })

    return () => {
      stopWatching()
      $isAppQuestionOpen.set(false)
      reply(openId, 'gone')
    }
  }, [openId])

  const keep = () => {
    if (question) {
      // After a confirm this comes second, and only the first answer counts.
      reply(question.id, 'keep')
      setQuestion({ ...question, isOpen: false })
    }
  }

  const keepRef = useRef(keep)
  keepRef.current = keep

  // Listening from the start, so it comes before whatever opens later and takes Escape for itself, such as
  // the find bar behind the question.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !event.isComposing && $isAppQuestionOpen.get()) {
        event.preventDefault()
        event.stopImmediatePropagation()
        keepRef.current()
      }
    }

    window.addEventListener('keydown', onKeyDown, { capture: true })

    return () => window.removeEventListener('keydown', onKeyDown, { capture: true })
  }, [])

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
      onClose={keep}
      onConfirm={() => reply(id, 'confirm')}
      open={isOpen}
      overEverything
      safeDefault
      title={prompt.message}
    />
  )
}
