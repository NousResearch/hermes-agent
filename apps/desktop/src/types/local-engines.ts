// Local engines (llama.cpp plus plugin-registered ones): mirrors
// hermes_cli/web_routers/local_engines.py and agent/local_engine.py.
export type LocalEngineModelState = 'loaded' | 'loading' | 'not_running' | 'stopped' | 'unknown' | 'unloaded'

export interface LocalEngineModel {
  id: string
  display_name: string
  state: LocalEngineModelState
  size_bytes: number | null
  context_length: number | null
  vision: boolean | null
  detail: string | null
  /** `<engine>:<model>`; llama.cpp ids stay bare. The only id chat selection uses. */
  qualified_id: string
}

export interface LocalEngineAvailability {
  installed: boolean
  version: string | null
  update_available: boolean
  reason: string | null
}

export interface LocalEngineStatus {
  server_running: boolean
  stopped: boolean
  detail: string | null
}

export interface LocalEngineView {
  name: string
  display_name: string
  /** null when the engine's availability call failed; see `error`. */
  availability: LocalEngineAvailability | null
  status: LocalEngineStatus | null
  models: LocalEngineModel[]
  can_add_models: boolean
  /** A failing engine call, user-facing; the rest of the row still renders. */
  error?: string
}

export interface LocalEngineField {
  key: string
  label: string
  type: 'bool' | 'choice' | 'int' | 'path' | 'str'
  default: unknown
  required: boolean
  help: string | null
  choices: string[]
}

export interface LocalEngineForm {
  title: string
  fields: LocalEngineField[]
  submit_label: string
}
