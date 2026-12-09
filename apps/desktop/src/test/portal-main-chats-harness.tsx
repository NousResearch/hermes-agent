import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ComponentProps, ReactNode } from 'react'
import { MemoryRouter } from 'react-router'

import { PortalSidebar } from '@/app/chat/sidebar/portal/portal-sidebar'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n'

const noop = () => undefined
const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })

export function MainChatsHarness({
  children,
  ...props
}: Partial<ComponentProps<typeof PortalSidebar>> & { children?: ReactNode }) {
  return (
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <StableNavigateProvider>
          <I18nProvider configClient={null} initialLocale="en">
            <RootTooltipProvider>
              <SidebarProvider className="h-full min-h-0">
                {children}
                <PortalSidebar
                  currentView="chat"
                  onArchiveSession={noop}
                  onBranchSession={noop}
                  onDeleteSession={noop}
                  onLoadMoreSessions={noop}
                  onManageCronJob={noop}
                  onNavigate={noop}
                  onNewSessionInWorkspace={noop}
                  onNewSessionSplit={noop}
                  onResumeSession={noop}
                  onRetrySessions={noop}
                  onTriggerCronJob={async () => undefined}
                  {...props}
                />
              </SidebarProvider>
            </RootTooltipProvider>
          </I18nProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
}
