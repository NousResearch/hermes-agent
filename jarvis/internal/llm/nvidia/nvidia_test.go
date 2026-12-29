package nvidia

import (
	"encoding/json"
	"os"
	"reflect"
	"testing"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm/openaicompat"
)

func TestKimiSchema(t *testing.T) {
	for name, tc := range map[string]struct{ in, want string }{
		"missing type and required": {
			`{"type":"object","properties":{"a":{"description":"x"},"o":{"properties":{}}}}`,
			`{"type":"object","required":[],"properties":{"a":{"type":"string","description":"x"},"o":{"type":"object","properties":{},"required":[]}}}`},
		"nullable union collapses": {
			`{"type":"object","required":["a"],"properties":{"a":{"description":"out","anyOf":[{"type":"integer","description":"in"},{"type":"null"}]}}}`,
			`{"type":"object","required":["a"],"properties":{"a":{"type":"integer","description":"out"}}}`},
		"type list": {
			`{"type":"object","required":[],"properties":{"a":{"type":["string","null"],"enum":["x","",null]}}}`,
			`{"type":"object","required":[],"properties":{"a":{"type":"string","enum":["x"]}}}`},
		"union keeps types on branches": {
			`{"type":"object","required":[],"properties":{"a":{"type":"string","anyOf":[{"enum":["x"]},{"type":"array","items":{}}]}}}`,
			`{"type":"object","required":[],"properties":{"a":{"anyOf":[{"type":"string","enum":["x"]},{"type":"array","items":{"type":"string"}}]}}}`},
	} {
		t.Run(name, func(t *testing.T) {
			var got, want any
			_ = json.Unmarshal(kimiSchema(json.RawMessage(tc.in)), &got)
			_ = json.Unmarshal([]byte(tc.want), &want)
			if !reflect.DeepEqual(got, want) {
				t.Errorf("got  %v\nwant %v", got, want)
			}
		})
	}
}

func TestAdjust(t *testing.T) {
	b := openaicompat.Body{Model: "moonshotai/kimi-k3.1-pro", Effort: "medium", Messages: []openaicompat.Message{{Role: "tool", Name: "f"}}}
	adjust(llm.Request{}, &b)
	if b.Effort != "high" || b.MaxTokens != defaultMaxTokens || b.Messages[0].Name != "" {
		t.Errorf("body = %+v", b)
	}
	b = openaicompat.Body{Model: "other/model", Effort: "medium", MaxTokens: 5}
	adjust(llm.Request{}, &b)
	if b.Effort != "medium" || b.MaxTokens != 5 {
		t.Errorf("Kimi rules leaked to another model: %+v", b)
	}
}

// TestLive talks to the real endpoint. It needs JARVIS_LIVE_TEST=1. Without NVIDIA_API_KEY it still
// checks that the real rejection is classified.
func TestLive(t *testing.T) {
	if os.Getenv("JARVIS_LIVE_TEST") == "" {
		t.Skip("JARVIS_LIVE_TEST is not set")
	}
	key := os.Getenv("NVIDIA_API_KEY")
	c := openaicompat.New(openaicompat.Options{BaseURL: DefaultBaseURL, APIKey: key, Model: "moonshotai/kimi-k3.1-pro", Dialect: Dialect(), Idle: time.Minute, Total: 3 * time.Minute})
	req := llm.Request{
		Messages: []llm.Message{{Role: llm.RoleUser, Content: "What is the weather in Recife? Use the tool."}},
		Tools:    []llm.ToolDef{{Name: "get_weather", Description: "Current weather of a city", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)}},
		Effort:   llm.EffortLow, MaxTokens: 2048,
	}
	resp, err := c.Complete(t.Context(), req, nil)
	if key == "" {
		if llm.KindOf(err) != llm.ErrAuth {
			t.Fatalf("without a key: resp %+v err %v", resp, err)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Message.ToolCalls) != 1 || resp.Message.ToolCalls[0].Name != "get_weather" || resp.Usage.Input == 0 {
		t.Errorf("resp = %+v", resp)
	}
}
