import '@hermes/shared/workflows/workflows.css'

import { host } from '@hermes/plugin-sdk'
import { type WorkflowHost, WorkflowHostProvider } from '@hermes/shared/workflows/host'
import { WorkflowPage as Editor } from '@hermes/shared/workflows/page'

import { hermesApi, profileScoped } from '@/api/client'
import { ComboboxInput } from '@/app/settings/combobox-input'
import { CodeEditor } from '@/components/chat/code-editor'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Textarea } from '@/components/ui/textarea'
import { Tip } from '@/components/ui/tooltip'
import { notify } from '@/store/notifications'

import { workflowRequest } from './api'

/** Radix reserves the empty value for a placeholder, so give a clear-selection item a private value. */
const emptyOption = '__hermes_workflow_clear_selection__'
const WorkflowSelect: WorkflowHost['Select'] = ({
  label,
  value,
  options,
  change,
  placeholder,
  disabled,
  className
}) => (
  <Select
    disabled={disabled}
    onValueChange={next => change(next === emptyOption ? '' : next)}
    value={value || (options.some(option => option.value === '') ? emptyOption : '')}
  >
    <SelectTrigger aria-label={label} className={`workflows-select ${className ?? ''}`}>
      <SelectValue placeholder={placeholder} />
    </SelectTrigger>
    <SelectContent>
      {options.map(option => (
        <SelectItem key={option.value} value={option.value || emptyOption}>
          {option.label}
        </SelectItem>
      ))}
    </SelectContent>
  </Select>
)

const workflowControls = {
  Button: ({ tone, icon, ...props }) => (
    <Button
      {...props}
      size={icon ? 'icon-sm' : 'sm'}
      variant={tone === 'primary' ? 'default' : tone === 'danger' ? 'destructive' : icon ? 'ghost' : 'outline'}
    />
  ),
  Input,
  Select: WorkflowSelect,
  Textarea,
  TabList: TabsList,
  Tab: ({ active: _active, ...props }) => <TabsTrigger {...props} />
} satisfies Pick<WorkflowHost, 'Button' | 'Input' | 'Textarea' | 'Select' | 'TabList' | 'Tab'>

/** Mount the workflow editor with Desktop's owner-scoped connection and controls. */
export function WorkflowPage({ connection, profile }: { connection: string; profile: string }) {
  return (
    <WorkflowHostProvider
      value={{
        ...workflowControls,
        request: workflowRequest(connection, profile),
        api: (path, target) => {
          const route = new URL(path, 'http://localhost')
          if (route.pathname !== '/api/profiles') {
            route.searchParams.set('profile', target)
          }
          return hermesApi({ ...profileScoped(target), connectionId: connection, path: route.pathname + route.search })
        },
        notify: message => notify({ kind: 'success', message }),
        openSession: (id, owner) =>
          host.openSession(id, {
            profile: owner,
            route: {
              connectionId: connection,
              mode: connection === 'local' ? 'local' : 'remote',
              profile: owner,
              targetProfile: owner
            },
            intent: 'tab'
          }),
        Icon: Codicon,
        Tip,
        Combobox: ComboboxInput,
        CodeEditor
      }}
    >
      <Editor connection={connection} profile={profile} />
    </WorkflowHostProvider>
  )
}
