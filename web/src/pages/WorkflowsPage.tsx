import { WorkflowPage } from '@hermes/shared/workflows/page'
import { WorkflowHostProvider, type WorkflowHost } from '@hermes/shared/workflows/host'
import { InspectorTab, InspectorTabList } from '@hermes/shared/workflows/tray'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { useToast } from '@nous-research/ui/hooks/use-toast'
import { Button } from '@nous-research/ui/ui/components/button'
import { Input } from '@nous-research/ui/ui/components/input'
import { TabsList, TabsTrigger } from '@nous-research/ui/ui/components/tabs'
import { Toast } from '@nous-research/ui/ui/components/toast'
import {
  Bell,
  Bot,
  Calendar,
  CircleCheck,
  Code,
  Database,
  Ellipsis,
  File,
  Filter,
  GitBranch,
  GitPullRequest,
  Globe,
  Link,
  Mail,
  Maximize,
  Network,
  Package,
  PanelsTopLeft,
  Play,
  Radio,
  Redo,
  Repeat2,
  Send,
  Timer,
  Workflow,
  Wrench,
  Zap,
  ZoomIn,
  ZoomOut
} from 'lucide-react'
import { cloneElement, type ReactElement, useId, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router'

import { useProfileScope } from '@/contexts/useProfileScope'
import { fetchJSON } from '@/lib/api'

import '@hermes/shared/workflows/workflows.css'
import './workflows-dashboard.css'
import { WorkflowCodeEditor } from './workflow-code-editor'

const icons: Record<string, typeof Workflow> = {
  mail: Mail,
  package: Package,
  database: Database,
  file: File,
  filter: Filter,
  bell: Bell,
  'git-pull-request': GitPullRequest,
  globe: Globe,
  link: Link,
  send: Send,
  tools: Wrench,
  zap: Zap,
  play: Play,
  ellipsis: Ellipsis,
  calendar: Calendar,
  broadcast: Radio,
  code: Code,
  'git-branch': GitBranch,
  'type-hierarchy-sub': Network,
  hubot: Bot,
  pass: CircleCheck,
  watch: Timer,
  layout: PanelsTopLeft,
  redo: Redo,
  sync: Repeat2,
  'zoom-in': ZoomIn,
  'zoom-out': ZoomOut,
  'screen-full': Maximize
}

const Icon: WorkflowHost['Icon'] = ({ name, size, className }) => {
  const Glyph = icons[name] ?? Workflow
  return <Glyph aria-hidden className={className} size={size} />
}

const Tip: WorkflowHost['Tip'] = ({ children, label }) =>
  cloneElement(children as ReactElement<{ title?: string }>, { title: label })

const Combobox: WorkflowHost['Combobox'] = ({ id, value, onChange, options, placeholder }) => {
  const list = useId()
  return (
    <>
      <Input
        id={id}
        list={list}
        value={value}
        placeholder={placeholder}
        onChange={event => onChange(event.target.value)}
      />
      <datalist id={list}>
        {options.map(option => (
          <option key={option} value={option} />
        ))}
      </datalist>
    </>
  )
}

/** Keep a named native select until the Dashboard Select can label its trigger. */
const WorkflowSelect: WorkflowHost['Select'] = ({ label, options, change, className, placeholder, ...props }) => (
  <select
    {...props}
    aria-label={label}
    className={`dashboard-workflow-field workflows-select ${className ?? ''}`}
    onChange={event => change(event.target.value)}
  >
    {placeholder && !options.some(option => option.value === '') && (
      <option value="" disabled>
        {placeholder}
      </option>
    )}
    {options.map(option => (
      <option key={option.value} value={option.value}>
        {option.label}
      </option>
    ))}
  </select>
)

const workflowControls = {
  Button: ({ tone, icon, ...props }) => (
    <Button
      {...props}
      size={icon ? 'icon' : 'sm'}
      destructive={tone === 'danger'}
      outlined={!tone && !icon}
      ghost={!tone && icon}
    />
  ),
  Input,
  Textarea: ({ className, ...props }) => (
    <textarea {...props} className={`dashboard-workflow-field ${className ?? ''}`} />
  ),
  Select: WorkflowSelect,
  TabList: props => <InspectorTabList {...props} component={TabsList} />,
  Tab: props => <InspectorTab {...props} component={TabsTrigger} />
} satisfies Pick<WorkflowHost, 'Button' | 'Input' | 'Textarea' | 'Select' | 'TabList' | 'Tab'>

/** Reuse the graph editor with the Dashboard's normal session, profile switcher, and chat route. */
export default function WorkflowsPage() {
  const { profile, currentProfile, setProfile } = useProfileScope()
  const [params] = useSearchParams()
  const owner = profile || currentProfile
  const workflowId = params.get('workflow') || undefined
  const navigate = useNavigate()
  const { toast, showToast } = useToast()
  const [query] = useState(() => new QueryClient())
  const address = (path: string, target: string) => {
    const url = new URL(path, window.location.origin)
    if (path !== '/api/profiles') url.searchParams.set('profile', target)
    return url.pathname + url.search
  }
  const host: WorkflowHost = {
    ...workflowControls,
    request: (path, method = 'GET', body) =>
      fetchJSON(address('/api/workflows' + path, owner), {
        method,
        ...(body === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      }),
    api: (path, target) => fetchJSON(address(path, target)),
    notify: message => showToast(message, 'success'),
    openSession: async (id, target) => {
      setProfile(target)
      await navigate('/chat?resume=' + encodeURIComponent(id))
    },
    Icon,
    Tip,
    Combobox,
    CodeEditor: WorkflowCodeEditor
  }
  return (
    <div className="dashboard-workflows">
      <QueryClientProvider client={query}>
        <WorkflowHostProvider value={host}>
          <WorkflowPage
            key={JSON.stringify([owner, workflowId])}
            connection="dashboard"
            profile={owner}
            workflowId={workflowId}
            showTitle={false}
          />
        </WorkflowHostProvider>
      </QueryClientProvider>
      <Toast toast={toast} />
    </div>
  )
}
