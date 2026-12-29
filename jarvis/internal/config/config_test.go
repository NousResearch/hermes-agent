package config

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func env(kv map[string]string) func(string) (string, bool) {
	return func(k string) (string, bool) { v, ok := kv[k]; return v, ok }
}

func TestDefaultsAreBounded(t *testing.T) {
	c, err := Load(env(map[string]string{"DATABASE_URL": "postgres://x"}))
	if err != nil {
		t.Fatal(err)
	}
	if c.LLM.Primary != (Route{"nvidia", "moonshotai/kimi-k3.1-pro"}) {
		t.Errorf("primary route = %+v", c.LLM.Primary)
	}
	if c.Agent.MaxIterations <= 0 || c.Agent.MaxIterations > MaxIterationsCeiling {
		t.Errorf("iterations must be bounded by default, got %d", c.Agent.MaxIterations)
	}
	if c.Tools.TerminalEnabled || c.Tools.BrowserEnabled {
		t.Error("terminal and browser must be opt-in")
	}
}

func TestInvalidValuesFailTogether(t *testing.T) {
	_, err := Load(env(map[string]string{
		"JARVIS_AGENT_MAX_ITERATIONS": "0",
		"JARVIS_AGENT_RUN_TIMEOUT":    "soon",
		"JARVIS_LLM_FALLBACKS":        "nvidia",
		"NVIDIA_BASE_URL":             "ftp://x",
	}))
	if err == nil {
		t.Fatal("expected errors")
	}
	for _, name := range []string{"DATABASE_URL", "JARVIS_AGENT_MAX_ITERATIONS", "JARVIS_AGENT_RUN_TIMEOUT", "JARVIS_LLM_FALLBACKS", "NVIDIA_BASE_URL"} {
		if !strings.Contains(err.Error(), name) {
			t.Errorf("error does not name %s: %v", name, err)
		}
	}
}

func TestFallbackKeepsColonsInModel(t *testing.T) {
	c, err := Load(env(map[string]string{"DATABASE_URL": "x", "JARVIS_LLM_FALLBACKS": "ollama:qwen3:8b, nvidia:z-ai/glm-5.3-flash", "JARVIS_AGENT_SLICE": "50s"}))
	if err != nil {
		t.Fatal(err)
	}
	if len(c.LLM.Fallbacks) != 2 || c.LLM.Fallbacks[0].Model != "qwen3:8b" || c.Agent.Slice != 50*time.Second {
		t.Errorf("got %+v slice %s", c.LLM.Fallbacks, c.Agent.Slice)
	}
}

func TestSecretFromFileNeverPrints(t *testing.T) {
	path := filepath.Join(t.TempDir(), "key")
	if err := os.WriteFile(path, []byte("nvapi-secret\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	c, err := Load(env(map[string]string{"DATABASE_URL": "postgres://u:hunter2@h/db", "NVIDIA_API_KEY_FILE": path}))
	if err != nil {
		t.Fatal(err)
	}
	if c.LLM.NVIDIAKey.Reveal() != "nvapi-secret" {
		t.Error("key was not read from the file")
	}
	for _, verb := range []string{"%v", "%+v", "%#v", "%s"} {
		if out := fmt.Sprintf(verb, c); strings.Contains(out, "nvapi-secret") || strings.Contains(out, "hunter2") {
			t.Errorf("%s leaks a secret: %s", verb, out)
		}
	}
}
