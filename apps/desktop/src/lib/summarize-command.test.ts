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

  describe('heredocs', () => {
    it('keeps a lone inherited-stdin script as one command', () => {
      const cmd = ["python3 - <<'PY'", 'import json', "print(json.dumps({'ok': True}))", 'PY'].join('\n')

      expect(summarizeShellCommand(cmd)).toBe("python3 - <<'PY'")
    })

    it('counts only the commands chained after a heredoc script', () => {
      const cmd = [
        "python3 - <<'PY'",
        'import json, subprocess',
        'out = subprocess.check_output(["opencli", "profile", "list"])',
        'data = json.loads(out)',
        'for p in data.get("data", {}).get("profiles", []):',
        '    print(p.get("contextId"), p.get("connected"))',
        'PY',
        'opencli profile list',
        'opencli doctor'
      ].join('\n')

      expect(summarizeShellCommand(cmd)).toBe("python3 - <<'PY' + 2 commands")
    })

    it('ignores separators, quotes and echoes inside the body', () => {
      const cmd = [
        'cat <<EOF',
        'a; b && c || d',
        "echo 'unbalanced",
        'echo not a command',
        'EOF',
        'ls -la'
      ].join('\n')

      expect(summarizeShellCommand(cmd)).toBe('cat <<EOF + 1 command')
    })

    it('handles tab-stripped heredocs', () => {
      expect(summarizeShellCommand('cat <<-EOF\n\t\techo hi\n\t\tline two\n\tEOF\necho ok')).toBe(
        'cat <<-EOF + 1 command'
      )
    })

    it('strips quoting and escaping markers from the terminator', () => {
      expect(summarizeShellCommand('cat <<"END"\nbody\nEND\necho ok')).toBe('cat <<"END" + 1 command')
      expect(summarizeShellCommand('cat <<\\EOF\nbody\nEOF\necho ok')).toBe('cat <<\\EOF + 1 command')
      expect(summarizeShellCommand("cat <<E'O'F\nbody\nEOF\necho ok")).toBe("cat <<E'O'F + 1 command")
      expect(summarizeShellCommand("cat <<$'E'F\nbody\nEF\necho ok")).toBe("cat <<$'E'F + 1 command")
    })

    it('handles CRLF bodies', () => {
      expect(summarizeShellCommand('cat <<EOF\r\nbody\r\nEOF\r\necho ok')).toBe('cat <<EOF + 1 command')
    })

    it('keeps same-line chaining while skipping the body', () => {
      expect(summarizeShellCommand('cat <<EOF && echo ok\nline1\nline2\nEOF')).toBe('cat <<EOF + 1 command')
    })

    it('queues multiple heredocs on one line', () => {
      expect(summarizeShellCommand("cat <<A <<'B'\nfirst body\nA\nsecond body\nB\necho ok")).toBe(
        "cat <<A <<'B' + 1 command"
      )
    })

    it('resumes splitting after the terminator line', () => {
      expect(summarizeShellCommand('cat <<EOF\nbody\nEOF\ncat /etc/hosts && ls')).toBe('cat <<EOF + 2 commands')
    })

    it('survives an unterminated heredoc at EOF', () => {
      expect(summarizeShellCommand('cat <<EOF\nline1\nline2')).toBe('cat <<EOF')
    })

    it('does not treat here-strings as heredocs', () => {
      expect(summarizeShellCommand('cat <<<EOF\nls -l')).toBe('cat <<<EOF + 1 command')
    })

    it('does not treat arithmetic shifts as heredocs', () => {
      expect(summarizeShellCommand('echo $((1<<2))\nnpm test')).toBe('echo $((1<<2)) + 1 command')
      expect(summarizeShellCommand('echo $(( 1 << 2 ))\nnpm test')).toBe('echo $(( 1 << 2 )) + 1 command')
    })

    it('does not treat a bare << as a heredoc', () => {
      expect(summarizeShellCommand('printf x <<\nnpm test')).toBe('printf x << + 1 command')
    })

    it('recognizes a heredoc glued to the command word', () => {
      expect(summarizeShellCommand("python3 -<<'PY'\nprint('hi')\nPY")).toBe("python3 -<<'PY'")
      expect(summarizeShellCommand("python3<<'PY'\nprint('hi')\nPY")).toBe("python3<<'PY'")
      expect(summarizeShellCommand('cat 0<<EOF\nbody\nEOF')).toBe('cat 0<<EOF')
    })

    it('skips bare arithmetic commands', () => {
      expect(summarizeShellCommand('(( n = 1 << 2 ))\nnpm test')).toBe('(( n = 1 << 2 )) + 1 command')
    })

    it('ignores heredoc openers inside shell comments', () => {
      expect(summarizeShellCommand('echo ready # example: <<EOF\nnpm test')).toBe(
        'echo ready # example: <<EOF + 1 command'
      )
    })

    it('joins backslash-newline continuations before reading the body', () => {
      expect(summarizeShellCommand('cat <<EOF \\\n && echo ok\nfirst\nEOF')).toBe('cat <<EOF + 1 command')
      expect(summarizeShellCommand('cat <<EOF\\\n && echo ok\nfirst\nEOF')).toBe('cat <<EOF + 1 command')
      expect(summarizeShellCommand('cat <<\\\nEOF\nbody\nEOF\necho ok')).toBe('cat <<EOF + 1 command')
      expect(summarizeShellCommand('cat <<E\\\nOF\nbody\nEOF\necho ok')).toBe('cat <<EOF + 1 command')
      expect(summarizeShellCommand('cat <<\\\n  EOF\nbody\nEOF\necho ok')).toBe('cat << EOF + 1 command')
      expect(summarizeShellCommand('echo one \\\n two')).toBe('echo one two')
    })

    it('keeps escaped characters literal', () => {
      expect(summarizeShellCommand('echo foo\\\\\nnpm test')).toBe('echo foo\\\\ + 1 command')
      expect(summarizeShellCommand('echo \\<<EOF\nnpm test')).toBe('echo \\<<EOF + 1 command')
    })

    it('scans nested subshells instead of treating them as arithmetic', () => {
      expect(summarizeShellCommand('((cd /a && npm test) && (cd /b && npm build))')).toBe('((cd /a + 3 commands')
      expect(summarizeShellCommand('((cat <<EOF\nbody\nEOF\n); echo ok)')).toBe('((cat <<EOF + 2 commands')
      expect(summarizeShellCommand('((echo "))" && npm test) && echo ok)')).toBe('((echo "))" + 2 commands')
    })

    it('ignores heredoc syntax inside parameter expansions', () => {
      expect(summarizeShellCommand('printf ${var:-<<EOF}\nnpm test')).toBe('printf ${var:-<<EOF} + 1 command')
      expect(summarizeShellCommand('printf ${a[1<<2]}\nnpm test')).toBe('printf ${a[1<<2]} + 1 command')
      expect(summarizeShellCommand('{ echo ${json//{/}; npm test; }')).toBe('{ echo ${json//{/} + 2 commands')
      expect(summarizeShellCommand('printf ${var:-${inner}}\nnpm test')).toBe('printf ${var:-${inner}} + 1 command')
      expect(summarizeShellCommand("echo ${a:-'\\'} && npm test")).toBe('npm test')
      expect(summarizeShellCommand("echo ${a:-'\\'} && echo ${b:-'\\'}")).toBe("echo ${a:-'\\'} && echo ${b:-'\\'}")
    })
  })
})
