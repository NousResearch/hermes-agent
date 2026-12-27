import { useAuiState } from '@assistant-ui/react'

import { useContributions } from '@/contrib'
import { ContribBoundary } from '@/contrib/react/boundary'
import { TRANSCRIPT_DELIVERY_AREA, type TranscriptDeliveryContribution, type TranscriptDeliveryProps } from '@/lib/chat-delivery'

export function TranscriptDelivery({ role }: Pick<TranscriptDeliveryProps, 'role'>) {
  const followUp = useAuiState(s => s.message.metadata.custom?.followUp as TranscriptDeliveryProps['followUp'] | undefined)

  return followUp ? <Decorations followUp={followUp} role={role} /> : null
}

function Decorations({ followUp, role }: Pick<TranscriptDeliveryProps, 'followUp' | 'role'>) {
  const items = useContributions(TRANSCRIPT_DELIVERY_AREA)
  const applied = useAuiState(s => s.message.metadata.custom?.applied === true)
  const pending = useAuiState(s => {
    const meta = s.message.metadata.custom

    return !!meta?.correctionId && !meta.applied && !meta.rowId && s.thread.isRunning
  })

  return items.map(({ data, id, source }) => {
    const Render = (data as TranscriptDeliveryContribution | undefined)?.render

    return Render ? (
      <ContribBoundary id={id} key={`${source ?? 'core'}:${id}`} variant="chip">
        <Render applied={applied} followUp={followUp} pending={pending} role={role} />
      </ContribBoundary>
    ) : null
  })
}
