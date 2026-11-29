import { host } from '@hermes/plugin-sdk'
import { WorkflowPage as Editor } from '@hermes/shared/workflows/page'
import { WorkflowHostProvider } from '@hermes/shared/workflows/host'

import { hermesApi, profileScoped } from '@/api/client'
import { ComboboxInput } from '@/app/settings/combobox-input'
import { CodeEditor } from '@/components/chat/code-editor'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { notify } from '@/store/notifications'

import { workflowRequest } from './api'

/** Mount the workflow editor with Desktop's owner-scoped connection and controls. */
export function WorkflowPage({ connection, profile }: { connection: string; profile: string }) {
  return <WorkflowHostProvider value={{
    request: workflowRequest(connection, profile),
    api: (path, target) => {
      const route = new URL(path, 'http://localhost')
      if (route.pathname !== '/api/profiles') route.searchParams.set('profile', target)
      return hermesApi({ ...profileScoped(target), connectionId: connection, path: route.pathname + route.search })
    },
    notify: message => notify({ kind: 'success', message }),
    openSession: (id, owner) => host.openSession(id, { profile: owner,
      route: { connectionId: connection, mode: connection === 'local' ? 'local' : 'remote', profile: owner, targetProfile: owner },
      intent: 'tab' }),
    Icon: Codicon,
    Tip,
    Combobox: ComboboxInput,
    CodeEditor,
  }}><Editor connection={connection} profile={profile} /></WorkflowHostProvider>
}
