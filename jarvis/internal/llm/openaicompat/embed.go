package openaicompat

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

// Embedder is an llm.Embedder over the /embeddings endpoint.
type Embedder struct{ c *Client }

// NewEmbedder builds an embedder. Options.Model names the embedding model.
func NewEmbedder(o Options) *Embedder { return &Embedder{New(o)} }

// Model implements llm.Embedder.
func (e *Embedder) Model() string { return e.c.o.Model }

// Embed implements llm.Embedder. Vectors come back in the order of texts.
func (e *Embedder) Embed(ctx context.Context, kind llm.EmbedKind, texts []string) ([][]float32, error) {
	ctx, cancel := context.WithTimeoutCause(ctx, e.c.o.Total, errTotal)
	defer cancel()
	watch := newIdleWatch(ctx, e.c.o.Idle)
	defer watch.stop()
	body := map[string]any{"model": e.c.o.Model, "input": texts, "encoding_format": "float"}
	if e.c.o.Dialect.EmbedInput != nil {
		maps.Copy(body, e.c.o.Dialect.EmbedInput(kind))
	}
	resp, err := e.c.post(watch.ctx, "/embeddings", body, "application/json")
	if err != nil {
		return nil, e.c.classifyTransport(watch, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, e.c.classifyStatus(resp)
	}
	var out struct {
		Data []struct {
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, e.c.fail(llm.ErrMalformed, "invalid embeddings answer", err)
	}
	vectors := make([][]float32, len(texts))
	for _, d := range out.Data {
		if d.Index < 0 || d.Index >= len(vectors) {
			return nil, e.c.fail(llm.ErrMalformed, fmt.Sprintf("embedding index %d out of range", d.Index), nil)
		}
		vectors[d.Index] = d.Embedding
	}
	for i, v := range vectors {
		if len(v) == 0 {
			return nil, e.c.fail(llm.ErrMalformed, fmt.Sprintf("no embedding for text %d", i), nil)
		}
	}
	return vectors, nil
}
