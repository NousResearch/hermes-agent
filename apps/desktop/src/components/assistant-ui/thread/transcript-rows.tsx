import { type ReactNode, startTransition, useEffect, useState } from 'react'

import { ComposerScopeProvider, useComposerScope } from '@/app/chat/composer/scope'
import { type ImageFrames, ImageFramesContext } from '@/hooks/use-media-image'

import { BranchTipProvider, useBranchTip } from './branch-tip'
import { type TranscriptRowKeys, TranscriptRowKeysContext } from './row-keys'
import { FoldToggleContext } from './work-fold-anchor'

/** What the mounted rows read about their chat. A chat switch moves both to the new chat before its messages
 *  arrive; following it at once redrew every message of the chat being left, right before they unmount
 *  (HADESK-866). The same messages follow a real change (a chat that got a new id) in a render of their own. */
function useRowChat(transcript: string) {
  const scope = useComposerScope()
  const branchTip = useBranchTip()
  const [shown, setShown] = useState({ branchTip, scope, transcript })

  useEffect(() => {
    startTransition(() => setShown({ branchTip, scope, transcript }))
  }, [branchTip, scope, transcript])

  return shown.transcript === transcript ? shown : { branchTip, scope }
}

export function TranscriptRows({
  children,
  ledger,
  onFoldToggle,
  transcript
}: {
  children: ReactNode
  transcript: string
  ledger: TranscriptRowKeys
  onFoldToggle: (opening: boolean) => void
}) {
  const [frames] = useState<ImageFrames>(() => new Map())
  const { branchTip, scope } = useRowChat(transcript)

  return (
    <ComposerScopeProvider value={scope}>
      <BranchTipProvider value={branchTip}>
        <TranscriptRowKeysContext value={ledger}>
          <FoldToggleContext value={onFoldToggle}>
            <ImageFramesContext value={frames}>{children}</ImageFramesContext>
          </FoldToggleContext>
        </TranscriptRowKeysContext>
      </BranchTipProvider>
    </ComposerScopeProvider>
  )
}
