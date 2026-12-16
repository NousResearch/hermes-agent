/** Test helper: an `execute_code` tool result as the tool returns it (`tools/code_kernel.py`), the
 *  script's stdout in `output`. A failed run carries its stderr after the stdout, as the tool does. */
export function codeRunResult(stdout: string, status: 'error' | 'success' = 'success'): string {
  const failed = status !== 'success'
  const traceback =
    'Traceback (most recent call last):\n  File "<cell>", line 4, in <module>\nRuntimeError: rewrite failed\n'

  return JSON.stringify({
    status,
    output: failed ? `${stdout}\n--- stderr ---\n${traceback}` : stdout,
    exit_code: failed ? 1 : 0,
    tool_calls_made: 0,
    duration_seconds: 0.21,
    kernel: { mode: 'session', reused: false, execution_count: 1, state_reset: failed },
    stdout_truncated: false,
    stdout_bytes_captured: stdout.length,
    stdout_bytes_total: stdout.length,
    stdout_bytes_omitted: 0,
    ...(failed ? { error: traceback } : {})
  })
}

/** What a script prints to declare one edition: `print(json.dumps({...}))`. */
export const declarationStdout = (path: string, report: Record<string, unknown>) =>
  `${JSON.stringify({ path, report })}\n`
