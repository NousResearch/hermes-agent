package terminal

import (
	"path"
	"regexp"
	"slices"
	"strings"

	"mvdan.cc/sh/v3/syntax"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// judge decides about a script from its syntax tree. Text patterns miss quoting, variables and
// nesting; the tree does not. What cannot be understood statically needs a person.
func judge(script string, lang syntax.LangVariant) tools.Assessment {
	j := &judgement{lang: lang, readOnly: true}
	j.script(script, 0)
	switch {
	case j.denied != "":
		return tools.Assessment{Verdict: permissions.Deny, Reason: j.denied}
	case j.asked != "":
		return tools.Assessment{Verdict: permissions.Ask, Reason: j.asked}
	default:
		return tools.Assessment{ReadOnly: j.readOnly, Reason: "runs a command"}
	}
}

type judgement struct {
	lang          syntax.LangVariant
	denied, asked string
	readOnly      bool
}

func (j *judgement) deny(why string) {
	if j.denied == "" {
		j.denied = why
	}
}

func (j *judgement) ask(why string) {
	if j.asked == "" {
		j.asked = why
	}
}

func (j *judgement) script(src string, depth int) {
	if depth > 5 {
		j.ask("scripts nested too deeply to be understood")
		return
	}
	file, err := syntax.NewParser(syntax.Variant(j.lang)).Parse(strings.NewReader(src), "")
	if err != nil {
		j.ask("the command could not be parsed")
		return
	}
	functions := map[string]bool{}
	syntax.Walk(file, func(n syntax.Node) bool {
		if f, ok := n.(*syntax.FuncDecl); ok {
			functions[f.Name.Value] = true
			j.readOnly = false
		}
		return true
	})
	syntax.Walk(file, func(n syntax.Node) bool {
		switch n := n.(type) {
		case *syntax.CallExpr:
			j.call(n, functions, depth)
		case *syntax.Redirect:
			j.redirect(n)
		case *syntax.BinaryCmd:
			j.pipe(n)
		case *syntax.Stmt:
			if n.Background || n.Coprocess {
				j.readOnly = false
			}
		case *syntax.ProcSubst, *syntax.DeclClause, *syntax.LetClause, *syntax.WhileClause, *syntax.CoprocClause:
			j.readOnly = false
		}
		return true
	})
}

func (j *judgement) call(c *syntax.CallExpr, functions map[string]bool, depth int) {
	if len(c.Assigns) > 0 {
		j.readOnly = false // PATH, LD_PRELOAD and others change what a harmless name runs
	}
	if len(c.Args) == 0 {
		return
	}
	args := make([]string, len(c.Args))
	static := true
	for i, w := range c.Args {
		s, ok := literal(w)
		if !ok {
			static = false
			if i == 0 {
				j.ask("the name of the command is only known when it runs")
				return
			}
			s = dynamic
		}
		args[i] = s
	}
	if !static {
		j.readOnly = false
	}
	if functions[args[0]] && args[0] == ":" {
		j.deny("fork bomb")
	}
	j.command(args, depth)
}

// dynamic stands for a word whose value is only known at run time.
const dynamic = "\x00"

// literal returns the value of a word without expansions.
func literal(w *syntax.Word) (string, bool) {
	var b strings.Builder
	var parts func([]syntax.WordPart, bool) bool
	parts = func(list []syntax.WordPart, quoted bool) bool {
		for _, p := range list {
			switch p := p.(type) {
			case *syntax.Lit:
				b.WriteString(unescape(p.Value, quoted))
			case *syntax.SglQuoted:
				if p.Dollar {
					return false
				}
				b.WriteString(p.Value)
			case *syntax.DblQuoted:
				if !parts(p.Parts, true) {
					return false
				}
			default:
				return false
			}
		}
		return true
	}
	ok := parts(w.Parts, false)
	return b.String(), ok
}

func unescape(s string, quoted bool) string {
	if !strings.Contains(s, `\`) {
		return s
	}
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] == '\\' && i+1 < len(s) && (!quoted || strings.IndexByte("$`\"\\\n", s[i+1]) >= 0) {
			i++
			if s[i] == '\n' {
				continue
			}
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

// wrappers run another command given in their arguments. The value lists options that take one.
var wrappers = map[string]string{
	"env": "uSC", "nohup": "", "nice": "n", "ionice": "cnp", "time": "fo", "timeout": "ks", "stdbuf": "ioe", "setsid": "",
	"command": "", "builtin": "", "exec": "a", "xargs": "aEIiLnPsd", "sudo": "ugpCDhRTUrt", "doas": "uC", "chroot": "", "unshare": "", "busybox": "", "watch": "n",
}

var shells = []string{"sh", "bash", "zsh", "dash", "ash", "ksh", "fish"}

func (j *judgement) command(args []string, depth int) {
	name := path.Base(args[0])
	rest := args[1:]
	if options, ok := wrappers[name]; ok {
		if name == "sudo" || name == "doas" || name == "chroot" || name == "unshare" {
			j.ask("asks for elevated privileges")
		}
		j.readOnly = false
		inner := skipOptions(rest, options, name == "env")
		if name == "timeout" && len(inner) > 0 {
			inner = inner[1:]
		}
		if len(inner) > 0 {
			if inner[0] == dynamic {
				j.ask("the name of the command is only known when it runs")
				return
			}
			j.command(inner, depth)
		}
		return
	}
	if slices.Contains(shells, name) {
		j.readOnly = false
		j.shell(rest, depth)
		return
	}
	if args[0] != name || !readOnlyCommand(name, rest) {
		j.readOnly = false
	}
	j.dangerous(name, rest, depth)
}

func skipOptions(args []string, withValue string, assignments bool) []string {
	for len(args) > 0 {
		a := args[0]
		switch {
		case a == "--":
			return args[1:]
		case len(a) == 2 && a[0] == '-' && strings.Contains(withValue, a[1:]) && len(args) > 1:
			args = args[2:]
		case strings.HasPrefix(a, "-"), assignments && strings.Contains(a, "="):
			args = args[1:]
		default:
			return args
		}
	}
	return nil
}

func (j *judgement) shell(args []string, depth int) {
	for i, a := range args {
		if strings.HasPrefix(a, "-") && !strings.HasPrefix(a, "--") && strings.Contains(a, "c") {
			if i+1 >= len(args) {
				return
			}
			if args[i+1] == dynamic {
				j.ask("runs a script that is only known when it runs")
				return
			}
			j.script(args[i+1], depth+1)
			return
		}
	}
}

var systemPaths = regexp.MustCompile(`^(?:/|/\*|~/?|~/\*|/(?:bin|boot|dev|etc|home|lib|lib64|opt|proc|root|sbin|sys|usr|var|Users|System|Library)(?:/\*?)?)$`)

func (j *judgement) dangerous(name string, args []string, depth int) {
	if strings.HasPrefix(name, "mkfs.") {
		name = "mkfs"
	}
	switch name {
	case "rm":
		if hasFlag(args, 'r', "--recursive") || hasFlag(args, 'R', "") {
			j.deleteTree(args)
		}
		if hasFlag(args, 0, "--no-preserve-root") {
			j.deny("deletes the root of the system")
		}
	case "mkfs", "fdisk", "parted", "sfdisk", "wipefs", "shred", "diskutil", "format":
		j.deny("rewrites a disk")
	case "dd":
		for _, a := range args {
			if v, ok := strings.CutPrefix(a, "of="); ok && isDevice(v) {
				j.deny("writes directly to a disk")
			}
		}
		j.ask("copies raw data")
	case "shutdown", "reboot", "halt", "poweroff", "init", "telinit":
		j.deny("turns off or restarts this machine; use the computer tools for that")
	case "systemctl", "service", "launchctl":
		if slices.ContainsFunc(args, func(a string) bool {
			return slices.Contains([]string{"poweroff", "reboot", "halt", "kexec", "rescue", "emergency"}, a)
		}) {
			j.deny("turns off or restarts this machine; use the computer tools for that")
		}
		j.ask("controls system services")
	case "chmod", "chown", "chgrp":
		if hasFlag(args, 'R', "--recursive") {
			if slices.ContainsFunc(args, systemPaths.MatchString) {
				j.deny("changes permissions of the whole system")
			}
			j.ask("changes permissions recursively")
		}
	case "eval", "source", ".", "trap", "alias":
		j.ask("runs or redefines commands that cannot be checked beforehand")
	case "find":
		j.find(args, depth)
	case "git":
		if risky := gitRisk(args); risky != "" {
			j.ask(risky)
		}
	case "kill", "pkill", "killall":
		if slices.Contains(args, "-1") && slices.Contains(args, "-9") {
			j.deny("kills every process")
		}
		j.ask("stops processes")
	case "crontab", "at", "batch":
		j.ask("schedules commands outside the agent's control")
	case "nc", "ncat", "netcat", "socat", "telnet", "ssh", "scp", "rsync", "ftp", "sftp":
		j.ask("opens a connection to another machine")
	case "curl", "wget":
		if slices.ContainsFunc(args, uploads) {
			j.ask("sends data to another machine")
		}
	case "docker", "podman", "kubectl", "terraform", "aws", "gcloud", "az", "gh", "vercel", "npm", "pip", "pip3", "apt", "apt-get", "brew", "dnf", "yum", "pacman":
		j.ask("may change something outside the workspace")
	case "python", "python3", "node", "perl", "ruby", "php", "osascript", "powershell", "pwsh":
		if slices.ContainsFunc(args, func(a string) bool {
			return a == "-c" || a == "-e" || a == "-r" || a == "--eval" || strings.EqualFold(a, "-Command")
		}) {
			j.ask("runs inline code that is not checked")
		}
	}
	if slices.ContainsFunc(args, security.IsSecretPath) {
		j.ask("touches a file that usually holds credentials")
	}
}

func (j *judgement) deleteTree(args []string) {
	j.ask("deletes a directory tree")
	for _, a := range args {
		if a == dynamic {
			j.ask("deletes a path that is only known when it runs")
		} else if systemPaths.MatchString(path.Clean(a)) || systemPaths.MatchString(a) || a == "." || a == ".." || a == "./" || a == "*" || strings.HasPrefix(path.Clean(a), "../") {
			if a == "." || a == "./" || a == "*" {
				j.ask("deletes the whole current directory")
				continue
			}
			j.deny("deletes a system directory or something outside the workspace")
		}
	}
}

func (j *judgement) find(args []string, depth int) {
	for i, a := range args {
		switch a {
		case "-delete":
			j.ask("deletes every file it finds")
		case "-exec", "-execdir", "-ok", "-okdir":
			j.readOnly = false
			if i+1 < len(args) && args[i+1] != dynamic {
				j.command(args[i+1:], depth+1)
			}
		}
	}
}

func gitRisk(args []string) string {
	sub := skipOptions(args, "Cc", false)
	if len(sub) == 0 {
		return ""
	}
	switch rest := sub[1:]; sub[0] {
	case "push":
		if hasFlag(rest, 'f', "--force") || hasFlag(rest, 0, "--force-with-lease") || hasFlag(rest, 0, "--mirror") || hasFlag(rest, 'd', "--delete") {
			return "rewrites or deletes remote history"
		}
		return "publishes commits"
	case "reset":
		if hasFlag(rest, 0, "--hard") {
			return "discards uncommitted work"
		}
	case "clean":
		return "deletes untracked files"
	case "checkout", "restore", "switch":
		return "may discard uncommitted work"
	case "branch", "tag", "stash":
		if hasFlag(rest, 'D', "--delete") || hasFlag(rest, 'd', "") || slices.Contains(rest, "drop") || slices.Contains(rest, "clear") {
			return "deletes work kept in git"
		}
	case "config":
		return "changes the git configuration"
	}
	return ""
}

func uploads(a string) bool {
	for _, f := range []string{"-d", "-F", "-T", "--data", "--form", "--upload-file", "--post-", "--body-", "-X", "--request"} {
		if strings.HasPrefix(a, f) {
			return true
		}
	}
	return false
}

func hasFlag(args []string, short byte, long string) bool {
	for _, a := range args {
		if a == "--" {
			return false
		}
		if long != "" && (a == long || strings.HasPrefix(a, long+"=")) {
			return true
		}
		if short != 0 && len(a) > 1 && a[0] == '-' && a[1] != '-' && strings.IndexByte(a, short) > 0 {
			return true
		}
	}
	return false
}

func isDevice(p string) bool {
	return strings.HasPrefix(p, "/dev/") && !slices.Contains([]string{"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"}, p)
}

func (j *judgement) redirect(r *syntax.Redirect) {
	switch r.Op {
	case syntax.RdrIn, syntax.Hdoc, syntax.DashHdoc, syntax.WordHdoc, syntax.DplIn, syntax.DplOut:
		if r.Op == syntax.RdrIn {
			if p, ok := literal(r.Word); !ok || !insideWorkspace(p) {
				j.readOnly = false
			}
		}
		return
	}
	target, ok := literal(r.Word)
	if ok && target == "/dev/null" {
		return
	}
	j.readOnly = false
	switch {
	case ok && isDevice(target):
		j.deny("writes directly to a device")
	case ok && (strings.HasPrefix(target, "/etc/") || strings.HasPrefix(target, "/usr/") || strings.HasPrefix(target, "/boot/")):
		j.ask("overwrites a system file")
	case ok && security.IsSecretPath(target):
		j.ask("touches a file that usually holds credentials")
	}
}

// pipe catches downloads that go straight into an interpreter.
func (j *judgement) pipe(b *syntax.BinaryCmd) {
	if b.Op != syntax.Pipe && b.Op != syntax.PipeAll {
		return
	}
	from, to := firstNames(b.X), firstNames(b.Y)
	interpreter := func(n string) bool {
		return slices.Contains(shells, n) || slices.Contains([]string{"python", "python3", "node", "perl", "ruby", "php", "sudo"}, n)
	}
	if slices.ContainsFunc(from, func(n string) bool { return n == "curl" || n == "wget" || n == "base64" }) && slices.ContainsFunc(to, interpreter) {
		j.ask("runs code downloaded or decoded on the fly")
	}
}

func firstNames(s *syntax.Stmt) []string {
	var out []string
	syntax.Walk(s, func(n syntax.Node) bool {
		if c, ok := n.(*syntax.CallExpr); ok && len(c.Args) > 0 {
			if name, ok := literal(c.Args[0]); ok {
				out = append(out, path.Base(name))
			}
		}
		return true
	})
	return out
}

// readers only read, whatever their arguments, as long as those stay inside the workspace. git is
// not here: its configuration can make a simple "git status" run a program.
var readers = []string{"ls", "pwd", "echo", "printf", "cat", "head", "tail", "wc", "grep", "egrep", "fgrep", "cut", "tr", "uniq", "date", "whoami",
	"uname", "du", "df", "stat", "file", "which", "basename", "dirname", "true", "false", "test", "[", "diff", "cmp", "nl", "tac", "seq", "sleep", "cd", "find"}

func readOnlyCommand(name string, args []string) bool {
	if !slices.Contains(readers, name) {
		return false
	}
	for _, a := range args {
		if a == dynamic || !insideWorkspace(a) {
			return false
		}
		if name == "find" && (a == "-delete" || strings.HasPrefix(a, "-exec") || strings.HasPrefix(a, "-ok") || strings.HasPrefix(a, "-fprint") || a == "-fls") {
			return false
		}
		if name == "date" && (strings.HasPrefix(a, "-s") || strings.HasPrefix(a, "--set")) {
			return false
		}
		if name == "file" && (strings.HasPrefix(a, "-C") || strings.HasPrefix(a, "--compile")) {
			return false
		}
	}
	return true
}

// insideWorkspace accepts words that cannot name a file outside the working directory. Options that
// carry a path, such as --file=/etc/passwd, count too.
func insideWorkspace(a string) bool {
	if security.IsSecretPath(a) || strings.HasPrefix(a, "~") {
		return false
	}
	for _, part := range strings.FieldsFunc(a, func(r rune) bool { return r == '=' || r == ':' || r == ',' }) {
		if strings.HasPrefix(part, "/") || strings.HasPrefix(part, "~") || security.IsSecretPath(part) {
			return false
		}
	}
	if i := strings.IndexByte(a, '/'); strings.HasPrefix(a, "-") && i >= 0 {
		return false
	}
	return !slices.Contains(strings.Split(a, "/"), "..")
}
