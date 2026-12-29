// Package ollama adapts the chat-completions client to a local Ollama server, for conversations that
// must not leave the machine.
package ollama

import (
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm/openaicompat"
)

// Dialect returns the Ollama adjustments.
func Dialect() openaicompat.Dialect {
	return openaicompat.Dialect{Name: "ollama", Adjust: func(_ llm.Request, b *openaicompat.Body) {
		if b.Effort == string(llm.EffortMax) {
			b.Effort = string(llm.EffortHigh)
		}
	}}
}
