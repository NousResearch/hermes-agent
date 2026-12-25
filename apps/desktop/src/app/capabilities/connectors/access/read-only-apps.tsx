import { ConnectorLogo } from '@/components/ui/connector-logo'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { connectorSubject } from '@/lib/connector-tools'
import { ExternalLink } from '@/lib/external-link'
import { admitPreviewExternalUrl } from '@/lib/preview-external'

import { PageCard, PageSection } from '../../../redesign/page-section'
import { useConnectorsListQuery } from '../data/queries'

/** The account's apps where no login may change access: what the agent can use, and where to manage it. */
export function useReadOnlyApps(scope: ProfileScope, active: boolean) {
  const { t } = useI18n()
  const enabled = active && !window.hermesDesktop?.portalAgentAccess
  const list = useConnectorsListQuery(scope, enabled)
  const agent = enabled && list.data?.agent
  if (!agent) {
    return null
  }
  const apps = list.data?.connectors.filter(app => app.connected && app.enabled) ?? []
  const copy = t.connectors.access
  return (
    <PageSection
      action={
        admitPreviewExternalUrl(agent.access_page) && (
          <ExternalLink className="inline-flex min-h-9 items-center" href={agent.access_page} native>
            {copy.portal}
          </ExternalLink>
        )
      }
      title={copy.readOnly}
    >
      <PageCard>
        <ul className="grid gap-4 py-4 sm:grid-cols-2">
          {apps.map(({ connector }) => {
            const subject = connectorSubject(connector)
            return (
              <li
                className="flex min-w-0 items-center gap-3 text-(length:--portal-type-ui-size) font-medium"
                key={connector}
              >
                <ConnectorLogo connector={subject} />
                <span className="truncate">{subject.title}</span>
              </li>
            )
          })}
          {!apps.length && <li className="text-(--portal-text-secondary)">{copy.noApps}</li>}
        </ul>
      </PageCard>
    </PageSection>
  )
}
