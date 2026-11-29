import { createContext, type ComponentType, type ReactNode, useContext } from 'react'

export type WorkflowMethod = 'GET' | 'PUT' | 'POST' | 'DELETE'
export type WorkflowRequest = <T>(suffix: string, method?: WorkflowMethod, body?: unknown) => Promise<T>

export interface WorkflowHost {
  request: WorkflowRequest
  api: <T>(path: string, profile: string) => Promise<T>
  notify: (message: string) => void
  openSession: (id: string, profile: string) => Promise<unknown>
  Icon: ComponentType<{ name: string; size?: string; className?: string }>
  Tip: ComponentType<{ label: string; children: ReactNode }>
  Combobox: ComponentType<{ id: string; value: string; placeholder: string; onChange: (value: string) => void
    browseOnFocus: boolean; options: readonly string[]; renderOption: (value: string) => ReactNode }>
  CodeEditor: ComponentType<{ ariaLabel: string; autoFocus: boolean; filePath: string; initialValue: string
    disabled: boolean; onChange: (value: string) => void; onSave?: () => void }>
}

const HostContext = createContext<WorkflowHost | undefined>(undefined)
export const WorkflowHostProvider = HostContext.Provider

/** Bind the shared editor to the active browser or Desktop owner and shell controls. */
export function useWorkflowHost(): WorkflowHost {
  const host = useContext(HostContext)
  if (!host) throw new Error('Workflow editor host is unavailable')
  return host
}
