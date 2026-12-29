// Package scheduler starts agent work at chosen times.
//
// The four ways to write a time, and the rule for missed ones, are adapted from Hermes Agent (MIT,
// Nous Research): cron/jobs.py.
package scheduler

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/robfig/cron/v3"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
)

// Spec is a parsed schedule: one time, or a repetition.
type Spec struct {
	text     string
	once     time.Time
	interval time.Duration
	cron     cron.Schedule
	loc      *time.Location
}

const minInterval = time.Minute

var durationPattern = regexp.MustCompile(`^(\d{1,5})\s*(m|min|mins|minutes?|h|hrs?|hours?|d|days?)$`)

func parseDuration(s string) (time.Duration, bool) {
	m := durationPattern.FindStringSubmatch(s)
	if m == nil {
		return 0, false
	}
	n, _ := strconv.Atoi(m[1])
	unit := map[byte]time.Duration{'m': time.Minute, 'h': time.Hour, 'd': 24 * time.Hour}[m[2][0]]
	return time.Duration(n) * unit, n > 0
}

// Parse reads "30m" (once, from now), "every 2h", a five-field cron expression, or an ISO date and
// time. Cron expressions, and dates without an offset, are in the given time zone.
func Parse(text, timezone string, now time.Time) (Spec, error) {
	text = strings.TrimSpace(text)
	loc, err := time.LoadLocation(timezone)
	if err != nil || timezone == "Local" {
		return Spec{}, apperr.Invalidf("unknown time zone %q; use a name such as America/Sao_Paulo", timezone)
	}
	s := Spec{text: text, loc: loc}
	lower := strings.ToLower(text)
	if d, ok := parseDuration(lower); ok {
		s.once = now.Add(d)
		// The stored text must mean the same later.
		s.text = s.once.In(loc).Format(time.RFC3339)
		return s, nil
	}
	if rest, ok := strings.CutPrefix(lower, "every "); ok {
		d, ok := parseDuration(strings.TrimSpace(rest))
		if !ok || d < minInterval {
			return Spec{}, apperr.Invalidf("%q is not an interval such as \"every 30m\" or \"every 2h\"", text)
		}
		s.interval = d
		return s, nil
	}
	for _, layout := range []string{time.RFC3339, "2006-01-02T15:04:05", "2006-01-02T15:04", "2006-01-02 15:04"} {
		if t, err := time.ParseInLocation(layout, text, loc); err == nil {
			s.once = t
			return s, nil
		}
	}
	if len(strings.Fields(text)) == 5 {
		c, err := cron.ParseStandard(text)
		if err != nil {
			return Spec{}, apperr.Invalidf("invalid cron expression: %v", err)
		}
		s.cron = c
		return s, nil
	}
	return Spec{}, apperr.Invalidf("%q is not a schedule. Use \"30m\", \"every 2h\", a cron expression such as \"0 9 * * 1-5\", or a date such as 2027-01-31T09:00", text)
}

// String returns the text to store.
func (s Spec) String() string { return s.text }

// Repeats reports whether there is more than one occurrence.
func (s Spec) Repeats() bool { return s.once.IsZero() }

// First returns the first occurrence after now, or false when there is none.
func (s Spec) First(now time.Time) (time.Time, bool) {
	if !s.Repeats() {
		return s.once, s.once.After(now)
	}
	return s.next(now, now)
}

// next returns the first occurrence after now of a repetition anchored at due.
func (s Spec) next(due, now time.Time) (time.Time, bool) {
	if s.interval > 0 {
		n := due.Add(s.interval)
		if !n.After(now) { // skip the missed ones, keeping the rhythm
			n = due.Add((now.Sub(due)/s.interval + 1) * s.interval)
		}
		return n, true
	}
	n := s.cron.Next(now.In(s.loc))
	return n, !n.IsZero() // an impossible date such as February 30 has no next
}

// grace is how late an occurrence may still run: half of its period, between two minutes and two
// hours. Beyond that the moment has passed.
func (s Spec) grace(due time.Time) time.Duration {
	if !s.Repeats() {
		return 2 * time.Hour
	}
	period := s.interval
	if period == 0 {
		period = s.cron.Next(due.In(s.loc)).Sub(due)
	}
	return min(max(period/2, 2*time.Minute), 2*time.Hour)
}

// Decide says what to do with an occurrence that was due: whether it still runs, and when the next
// one is. However long the service was down, at most one occurrence is caught up.
func (s Spec) Decide(due, now time.Time) (run bool, next *time.Time, note string) {
	if s.Repeats() {
		if n, ok := s.next(due, now); ok {
			next = &n
		}
	}
	late := now.Sub(due)
	if late > s.grace(due) {
		return false, next, fmt.Sprintf("skipped the occurrence of %s: the service was %s late", due.UTC().Format(time.RFC3339), late.Round(time.Second))
	}
	return true, next, ""
}
