import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import type { ApprovalRequest } from '@/store/prompts'

/** Which subagent asked. The name is model-written task text, so it is prose on its own labelled
 *  line above the command, never inside its block. The main agent draws nothing. */
export function ApprovalRequester({ request }: { request: Pick<ApprovalRequest, 'requestedBy' | 'requestedByMore'> }) {
  const { t } = useI18n()
  const copy = t.assistant.approval
  const { requestedBy, requestedByMore } = request

  if (!requestedBy) {
    return null
  }

  return (
    <p
      className="m-0 flex min-w-0 items-start gap-1.5 px-2.5 pt-1.5 text-xs leading-relaxed text-(--ui-text-primary)"
      data-slot="tool-approval-requester"
    >
      <Codicon className="mt-0.5 text-(--ui-text-secondary)" name="hubot" size="0.875rem" />
      <span className="min-w-0 [overflow-wrap:anywhere]">
        {copy.requestedBy(requestedByMore ? copy.requestedByMore(requestedBy, requestedByMore) : requestedBy)}
      </span>
    </p>
  )
}
