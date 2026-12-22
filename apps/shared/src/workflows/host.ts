import type { EditorView } from '@codemirror/view'
import {
  type ComponentProps,
  type ComponentType,
  createContext,
  type ReactNode,
  type RefObject,
  useContext
} from 'react'

export type WorkflowMethod = 'GET' | 'PUT' | 'POST' | 'DELETE'
export type WorkflowRequest = <T>(suffix: string, method?: WorkflowMethod, body?: unknown) => Promise<T>

export interface WorkflowButtonProps extends ComponentProps<'button'> {
  tone?: 'primary' | 'danger'
  icon?: boolean
}

export interface WorkflowSelectProps {
  label: string
  value: string
  options: readonly { value: string; label: string }[]
  placeholder?: string
  disabled?: boolean
  className?: string
  change: (value: string) => void
}

export interface WorkflowHost {
  Button: ComponentType<WorkflowButtonProps>
  Input: ComponentType<Omit<ComponentProps<'input'>, 'size' | 'prefix' | 'suffix'>>
  Textarea: ComponentType<ComponentProps<'textarea'>>
  Select: ComponentType<WorkflowSelectProps>
  TabList: ComponentType<ComponentProps<'div'>>
  Tab: ComponentType<{ value: string; active: boolean; children: ReactNode }>
  request: WorkflowRequest
  api: <T>(path: string, profile: string) => Promise<T>
  notify: (message: string) => void
  openSession: (id: string, profile: string) => Promise<unknown>
  Icon: ComponentType<{ name: string; size?: string; className?: string }>
  Tip: ComponentType<{ label: string; children: ReactNode }>
  Combobox: ComponentType<{
    id: string
    value: string
    placeholder: string
    onChange: (value: string) => void
    browseOnFocus: boolean
    options: readonly string[]
    renderOption: (value: string) => ReactNode
  }>
  CodeEditor: ComponentType<{
    ariaLabel: string
    autoFocus: boolean
    filePath: string
    initialValue: string
    framed?: boolean
    editorRef?: RefObject<EditorView | null>
    disabled: boolean
    onChange: (value: string) => void
    onSave?: () => void
  }>
}

const HostContext = createContext<WorkflowHost | undefined>(undefined)
export const WorkflowHostProvider = HostContext.Provider

/** Bind the shared editor to the active browser or Desktop owner and shell controls. */
export function useWorkflowHost(): WorkflowHost {
  const host = useContext(HostContext)
  if (!host) {
    throw new Error('Workflow editor host is unavailable')
  }
  return host
}
