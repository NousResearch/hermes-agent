import type { ReactNode } from 'react'

import type { ChatMessage } from '@/lib/chat-messages'

export const TRANSCRIPT_DELIVERY_AREA = 'transcript.delivery'

/** Only rows with a known follow-up action mount this inline decoration. */
export interface TranscriptDeliveryProps {
  role: 'user' | 'system'
  followUp: NonNullable<ChatMessage['followUp']>
  /** The gateway confirmed inclusion in context, not provider acknowledgement. */
  applied: boolean
  /** A live correction has a receipt but no application event yet. Both false means unconfirmed. */
  pending: boolean
}

export interface TranscriptDeliveryContribution {
  render: (props: TranscriptDeliveryProps) => ReactNode
}
