export interface ClipboardFilePath {
  path: string
  isDirectory: boolean
}

export interface ClipboardFilePathsResult {
  status: 'files' | 'empty' | 'unsupported' | 'failed'
  files: ClipboardFilePath[]
}
