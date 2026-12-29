// Package nvidia adapts the chat-completions client to NVIDIA NIM and to the model families it
// serves. The rules were verified in Hermes Agent (agent/moonshot_schema.py, the NVIDIA provider
// profile) and are not visible outside this package.
package nvidia

import (
	"encoding/json"
	"strings"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm/openaicompat"
)

// DefaultBaseURL is the hosted endpoint. A self-hosted NIM has the same API.
const DefaultBaseURL = "https://integrate.api.nvidia.com/v1"

const defaultMaxTokens = 16_384

// Dialect returns the NVIDIA adjustments.
func Dialect() openaicompat.Dialect {
	return openaicompat.Dialect{Name: "nvidia", Adjust: adjust, EmbedInput: embedInput}
}

func adjust(_ llm.Request, b *openaicompat.Body) {
	if b.MaxTokens == 0 {
		b.MaxTokens = defaultMaxTokens // the server default is short enough to cut tool arguments
	}
	for i := range b.Messages {
		b.Messages[i].Name = "" // NIM rejects the field on tool messages
	}
	if strings.HasPrefix(b.Model, "moonshotai/") {
		adjustKimi(b)
	}
}

func adjustKimi(b *openaicompat.Body) {
	switch llm.Effort(b.Effort) { // Kimi accepts low, high and max
	case llm.EffortMedium:
		b.Effort = string(llm.EffortHigh)
	case llm.EffortDefault, llm.EffortLow, llm.EffortHigh, llm.EffortMax:
	}
	for i, t := range b.Tools {
		b.Tools[i].Function.Parameters = kimiSchema(t.Function.Parameters)
	}
}

func embedInput(kind llm.EmbedKind) map[string]any {
	side := "passage"
	if kind == llm.EmbedQuery {
		side = "query"
	}
	return map[string]any{"input_type": side, "truncate": "END"}
}

// kimiSchema rewrites a JSON Schema to the subset Moonshot's validator accepts:
//  1. every property has a type;
//  2. with anyOf, the type goes on the branches; null branches are dropped and a single survivor
//     replaces the anyOf;
//  3. scalar enums have no null and no empty string;
//  4. every object lists required, even when empty.
func kimiSchema(raw json.RawMessage) json.RawMessage {
	if len(raw) == 0 {
		return raw
	}
	var root map[string]any
	if err := json.Unmarshal(raw, &root); err != nil {
		return raw // the registry already validated it; keep the original over guessing
	}
	out, err := json.Marshal(fixNode(root))
	if err != nil {
		return raw
	}
	return out
}

func fixNode(node map[string]any) map[string]any {
	for _, key := range []string{"properties", "$defs", "definitions"} {
		if children, ok := node[key].(map[string]any); ok {
			for name, child := range children {
				if c, ok := child.(map[string]any); ok {
					children[name] = fixNode(c)
				}
			}
		}
	}
	if items, ok := node["items"].(map[string]any); ok {
		node["items"] = fixNode(items)
	}
	for _, key := range []string{"anyOf", "oneOf"} {
		if branches, ok := node[key].([]any); ok {
			delete(node, key)
			return fixUnion(node, branches)
		}
	}
	if list, ok := node["type"].([]any); ok { // ["string","null"] is a union in disguise
		var branches []any
		for _, t := range list {
			branch := map[string]any{"type": t}
			keys := []string{"enum"}
			switch t {
			case "object":
				keys = []string{"properties", "required"}
			case "array":
				keys = []string{"items"}
			}
			for _, k := range keys {
				if v, has := node[k]; has {
					branch[k] = v
				}
			}
			branches = append(branches, branch)
		}
		for _, k := range []string{"type", "enum", "properties", "required", "items"} {
			delete(node, k)
		}
		return fixUnion(node, branches)
	}
	if _, isRef := node["$ref"]; isRef {
		return node
	}
	fixEnum(node)
	if _, ok := node["type"]; !ok {
		node["type"] = inferType(node)
	}
	if node["type"] == "object" {
		if _, ok := node["required"]; !ok {
			node["required"] = []any{}
		}
	}
	return node
}

func fixUnion(node map[string]any, branches []any) map[string]any {
	parentType := node["type"]
	delete(node, "type")
	var kept []any
	for _, b := range branches {
		branch, ok := b.(map[string]any)
		if !ok || branch["type"] == "null" {
			continue
		}
		if _, has := branch["type"]; !has && parentType != nil {
			branch["type"] = parentType
		}
		kept = append(kept, fixNode(branch))
	}
	switch len(kept) {
	case 0:
		node["type"] = "string"
	case 1:
		for k, v := range kept[0].(map[string]any) {
			if _, has := node[k]; !has { // the outer description wins
				node[k] = v
			}
		}
	default:
		node["anyOf"] = kept
	}
	return node
}

func fixEnum(node map[string]any) {
	values, ok := node["enum"].([]any)
	if !ok || node["type"] == "object" || node["type"] == "array" {
		return
	}
	kept := []any{}
	for _, v := range values {
		if v != nil && v != "" {
			kept = append(kept, v)
		}
	}
	if len(kept) == 0 {
		delete(node, "enum")
		return
	}
	node["enum"] = kept
}

func inferType(node map[string]any) string {
	if _, ok := node["properties"]; ok {
		return "object"
	}
	if _, ok := node["items"]; ok {
		return "array"
	}
	if values, ok := node["enum"].([]any); ok && len(values) > 0 {
		switch values[0].(type) {
		case float64:
			return "number"
		case bool:
			return "boolean"
		}
	}
	return "string"
}
