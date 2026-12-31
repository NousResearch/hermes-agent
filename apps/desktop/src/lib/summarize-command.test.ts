import { describe, expect, it } from 'vitest'

import { summarizeShellCommand } from './summarize-command'

describe('summarizeShellCommand', () => {
  it('strips a leading cd and trailing tail + status echo', () => {
    expect(
      summarizeShellCommand(
        'cd /Users/me/www/bb-rainbows && pnpm run lint 2>&1 | tail -10; echo "lint_exit=${PIPESTATUS[0]}"'
      )
    ).toBe('pnpm run lint')
  })

  it('keeps flags on the surviving command', () => {
    expect(summarizeShellCommand('cd /x && pnpm run preview --port 4317 2>&1')).toBe('pnpm run preview --port 4317')
  })

  it('drops a source/activate prefix', () => {
    expect(summarizeShellCommand('source .venv/bin/activate && pytest -q')).toBe('pytest -q')
  })

  it('skips leading env assignments', () => {
    expect(summarizeShellCommand('cd /x && NODE_ENV=test FOO=bar vitest run 2>&1 | tail -5')).toBe(
      'NODE_ENV=test FOO=bar vitest run'
    )
  })

  it('compacts a genuine multi-command compound without listing every command', () => {
    const compound = 'git add -A && git commit -m "wip"'
    expect(summarizeShellCommand(compound)).toBe('git add -A + 1 command')
  })

  it('leaves a single bare command untouched', () => {
    expect(summarizeShellCommand('git status --short')).toBe('git status --short')
  })

  it('does not split on operators inside quotes', () => {
    const cmd = 'git commit -m "fix: a | b && c"'
    expect(summarizeShellCommand(cmd)).toBe(cmd)
  })

  it('does not strip a redirection-looking char inside quotes', () => {
    expect(summarizeShellCommand('cd /x && git commit -m "a > b"')).toBe('git commit -m "a > b"')
  })

  it('handles empty / whitespace input', () => {
    expect(summarizeShellCommand('')).toBe('')
    expect(summarizeShellCommand('   ')).toBe('')
  })

  it('returns the original when every segment is plumbing', () => {
    const allSetup = 'cd /x && export FOO=1'
    expect(summarizeShellCommand(allSetup)).toBe(allSetup)
  })

  it('drops a leading echo banner around a single command', () => {
    expect(
      summarizeShellCommand(
        'echo "--- proto pnpm direct ---"; ~/.proto/tools/node/24.11.0/bin/pnpm --version 2>&1 | tail -3'
      )
    ).toBe('~/.proto/tools/node/24.11.0/bin/pnpm --version')
  })

  it('drops echo banners on both sides plus the trailing status echo', () => {
    expect(summarizeShellCommand('echo "--- build ---"; npm run build 2>&1 | tail -5; echo "build_exit=$?"')).toBe(
      'npm run build'
    )
  })

  it('compacts the corepack diagnostic command from session 20260624_231846_bdbd1e', () => {
    expect(
      summarizeShellCommand(
        'which node pnpm corepack; node -v; echo "---"; corepack --version 2>&1; echo "---pnpm via corepack---"; pnpm --version 2>&1 | tail -5'
      )
    ).toBe('which node pnpm corepack + 3 commands')
  })
})

describe('heredocs in terminal summaries', () => {
  it('counts only commands after the closing delimiter, even with shell operators in the script', () => {
    const script = "python3 - <<'PY'\nimport json\nprint('a && b'); print(2)\nPY"
    expect(summarizeShellCommand(script)).toBe("python3 - <<'PY'")
    expect(summarizeShellCommand(script + '\nopencli profile list\nopencli doctor')).toBe("python3 - <<'PY' + 2 commands")
  })

  it('requires a whole delimiter line and handles tab-stripping and CRLF', () => {
    expect(summarizeShellCommand('cat <<-EOF\r\n\tEOF extra\r\n\tEOF\r\npwd')).toBe('cat <<-EOF + 1 command')
  })

  it('consumes multiple bodies in declaration order', () => {
    const command = 'cat <<A << "B"\nfirst\nA\nsecond\nB\necho done'
    expect(summarizeShellCommand(command)).toBe('cat <<A << "B" + 1 command')
  })

  it('keeps commands after quoted operators, comments and here-strings', () => {
    expect(summarizeShellCommand('echo hi # <<END\npwd\nEND')).toBe('echo hi # <<END + 2 commands')
    expect(summarizeShellCommand('echo "<<END"\npwd\nEND')).toBe('echo "<<END" + 2 commands')
    expect(summarizeShellCommand('cat <<<END\npwd\nEND')).toBe('cat <<<END + 2 commands')
  })
})
