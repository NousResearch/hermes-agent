package observability

import (
	"bytes"
	"errors"
	"log/slog"
	"strings"
	"testing"
)

func TestLoggerRedactsStringsAndErrors(t *testing.T) {
	var buf bytes.Buffer
	log := NewLogger(&buf, slog.LevelInfo)
	log.With("url", "postgres://u:hunter2pw@h/db").Error("failed", "err", errors.New("Authorization: Bearer abcdef123456789"))
	if out := buf.String(); strings.Contains(out, "hunter2pw") || strings.Contains(out, "abcdef123456789") {
		t.Errorf("secret in log line: %s", out)
	}
}
