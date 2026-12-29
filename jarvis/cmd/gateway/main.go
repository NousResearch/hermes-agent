// Command gateway controls the devices of a private network on behalf of the agent. It listens on no
// port: it asks the API for commands and reports what it observed.
package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/gateway"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
)

var version = "dev" // set by the linker

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "jarvis-gateway:", err)
		os.Exit(1)
	}
}

func run() error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	token := os.Getenv("JARVIS_GATEWAY_TOKEN")
	if path := os.Getenv("JARVIS_GATEWAY_TOKEN_FILE"); token == "" && path != "" {
		raw, err := os.ReadFile(path) //nolint:gosec // the operator names the file
		if err != nil {
			return err
		}
		token = strings.TrimSpace(string(raw))
	}
	client, err := gateway.NewClient(os.Getenv("JARVIS_URL"), token, os.Getenv("JARVIS_GATEWAY_INSECURE") == "true")
	if err != nil {
		return err
	}
	path := os.Getenv("JARVIS_GATEWAY_CONFIG")
	if path == "" {
		return errors.New("JARVIS_GATEWAY_CONFIG must name the file that lists the devices")
	}
	drivers, err := gateway.LoadDrivers(path)
	if err != nil {
		return err
	}
	return gateway.New(client, drivers, version, observability.NewLogger(os.Stdout, 0)).Run(ctx)
}
