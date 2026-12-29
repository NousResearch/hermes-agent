package app

import (
	"fmt"
	"log/slog"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/config"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm/nvidia"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm/ollama"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm/openaicompat"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm/privacy"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm/resilient"
)

// vendor returns the client options of a provider.
func vendor(c config.LLM, name, model string) (openaicompat.Options, error) {
	o := openaicompat.Options{Model: model, Idle: c.IdleTimeout, Total: c.RequestTimeout}
	switch name {
	case "nvidia":
		o.BaseURL, o.APIKey, o.Dialect = c.NVIDIABaseURL, c.NVIDIAKey.Reveal(), nvidia.Dialect()
	case "ollama":
		o.BaseURL, o.Dialect = c.OllamaBaseURL, ollama.Dialect()
	case "openai":
		o.BaseURL, o.APIKey, o.Dialect = c.OpenAICompatBase, c.OpenAICompatKey.Reveal(), openaicompat.Dialect{Name: "openai"}
	default:
		return o, fmt.Errorf("unknown provider %q", name)
	}
	return o, nil
}

// remote reports whether a provider receives data outside the user's machine.
func remote(name string) bool { return name != "ollama" }

// newProvider chains the routes: the primary first, then the fallbacks. Each remote route removes
// credentials, and personal data when configured, before anything leaves.
func newProvider(c config.LLM, log *slog.Logger) (llm.Provider, error) {
	var routes []resilient.Route
	for _, r := range append([]config.Route{c.Primary}, c.Fallbacks...) {
		o, err := vendor(c, r.Provider, r.Model)
		if err != nil {
			return nil, err
		}
		routes = append(routes, resilient.Route{Provider: privacy.Wrap(openaicompat.New(o), c.RedactPII && remote(r.Provider)), Model: r.Model})
	}
	return resilient.New(resilient.Options{MaxAttempts: c.MaxAttempts, Log: log}, routes...), nil
}

// newEmbedder returns nil when semantic search is not configured.
func newEmbedder(c config.Config) (llm.Embedder, error) {
	if c.Embed.Model == "" {
		return nil, nil
	}
	o, err := vendor(c.LLM, c.Embed.Provider, c.Embed.Model)
	if err != nil {
		return nil, err
	}
	return privacy.WrapEmbedder(openaicompat.NewEmbedder(o), c.LLM.RedactPII && remote(c.Embed.Provider)), nil
}
