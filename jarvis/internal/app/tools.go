package app

import (
	"fmt"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/memory"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/scheduler"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools/browser"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools/filesystem"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools/session"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools/terminal"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools/web"
)

// registerTools fills the registry with what this process is configured to offer.
func (a *App) registerTools(r *tools.Registry, extra ...tools.Tool) error {
	list := session.Tools(a.Store, memory.Terms)
	list = append(list, a.Memory.Tools()...)
	list = append(list, a.Skills.Tools()...)
	list = append(list, a.Devices.Tools()...)
	list = append(list, &scheduler.Tool{Service: a.Schedules})
	list = append(list, extra...)
	list = append(list, web.NewFetch(security.PublicTransport(10*time.Second)))
	if a.Config.Tools.BrowserEnabled {
		b := browser.New(a.Config.Tools.ChromePath, security.PublicDialer(10*time.Second).DialContext, a.Log)
		a.onClose(b.Close)
		list = append(list, b.Tools()...)
	}
	if dir := a.Config.Tools.Workspace; dir != "" {
		ws, err := filesystem.Open(dir)
		if err != nil {
			return fmt.Errorf("JARVIS_WORKSPACE: %w", err)
		}
		a.onClose(func() { _ = ws.Close() })
		list = append(list, ws.Tools()...)
		if a.Config.Tools.TerminalEnabled {
			t, err := terminal.New(dir)
			if err != nil {
				return err
			}
			list = append(list, t)
		}
	}
	return r.Register(list...)
}
