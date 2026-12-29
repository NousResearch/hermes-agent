// Command cli (installed as `jarvis`) administers the database and talks to the API.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"slices"
	"strings"
	"syscall"
)

type command struct {
	usage string
	help  string
	run   func(ctx context.Context, env environment, args []string) error
}

// environment is what commands use to reach the outside, so tests can replace it.
type environment struct {
	in       io.Reader
	out, err io.Writer
	lookup   func(string) (string, bool)
}

func commands() map[string]command {
	return map[string]command{
		"chat":         {"[-m MESSAGE] [-session ID]", "talk to the agent (JARVIS_URL, JARVIS_TOKEN)", chat},
		"migrate":      {"", "apply pending database migrations", migrate},
		"user create":  {"-name NAME [-permissions a,b]", "create a user", userCreate},
		"user list":    {"", "list users", userList},
		"user permit":  {"-user ID -permissions a,b", "replace the tool permissions of a user", userPermit},
		"token issue":  {"-user ID [-name N] [-scopes a,b] [-ttl 720h]", "issue an API token (shown once)", tokenIssue},
		"gateway add":  {"-user ID -name NAME", "register a device gateway and print its token (shown once)", gatewayAdd},
		"token revoke": {"-id ID", "revoke an API token", tokenRevoke},
	}
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	err := dispatch(ctx, environment{os.Stdin, os.Stdout, os.Stderr, os.LookupEnv}, os.Args[1:])
	if err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, "jarvis:", err)
		os.Exit(1)
	}
}

func dispatch(ctx context.Context, env environment, args []string) error {
	all := commands()
	for words := min(2, len(args)); words > 0; words-- {
		if c, ok := all[strings.Join(args[:words], " ")]; ok {
			return c.run(ctx, env, args[words:])
		}
	}
	names := make([]string, 0, len(all))
	for n := range all {
		names = append(names, n)
	}
	slices.Sort(names)
	fmt.Fprintln(env.err, "usage: jarvis <command> [flags]")
	for _, n := range names {
		fmt.Fprintf(env.err, "  %-40s %s\n", strings.TrimSpace(n+" "+all[n].usage), all[n].help)
	}
	if len(args) == 0 || args[0] == "help" || args[0] == "-h" || args[0] == "--help" {
		return nil
	}
	return fmt.Errorf("unknown command %q", strings.Join(args, " "))
}

func newFlags(env environment, name string) *flag.FlagSet {
	f := flag.NewFlagSet("jarvis "+name, flag.ContinueOnError)
	f.SetOutput(env.err)
	return f
}
