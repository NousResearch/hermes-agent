package scheduler

import (
	"testing"
	"time"
)

func at(s string) time.Time {
	t, err := time.Parse(time.RFC3339, s)
	if err != nil {
		panic(err)
	}
	return t
}

func TestParse(t *testing.T) {
	now := at("2027-03-10T12:00:00Z") // a Wednesday
	for _, tc := range []struct{ text, zone, first string }{
		{"30m", "UTC", "2027-03-10T12:30:00Z"},
		{"2 hours", "UTC", "2027-03-10T14:00:00Z"},
		{"every 2h", "UTC", "2027-03-10T14:00:00Z"},
		{"Every 1 day", "UTC", "2027-03-11T12:00:00Z"},
		{"0 9 * * 1-5", "UTC", "2027-03-11T09:00:00Z"},
		{"0 9 * * *", "America/Sao_Paulo", "2027-03-11T12:00:00Z"},
		{"2027-03-12T08:00", "America/Sao_Paulo", "2027-03-12T11:00:00Z"},
		{"2027-03-12T08:00:00Z", "America/Sao_Paulo", "2027-03-12T08:00:00Z"},
	} {
		s, err := Parse(tc.text, tc.zone, now)
		if err != nil {
			t.Errorf("%q: %v", tc.text, err)
			continue
		}
		first, ok := s.First(now)
		if !ok || !first.Equal(at(tc.first)) {
			t.Errorf("%q in %s: first %s, want %s", tc.text, tc.zone, first.UTC(), tc.first)
		}
		// The stored text must mean the same when it is read later.
		if again, err := Parse(s.String(), tc.zone, now.Add(time.Minute)); err != nil {
			t.Errorf("stored %q: %v", s, err)
		} else if !again.Repeats() && !again.once.Equal(first) {
			t.Errorf("%q moved to %s after being stored", tc.text, again.once)
		}
	}
	for _, bad := range []string{"", "soon", "every", "every 10s", "every 0m", "0m", "* * * *", "61 * * * *", "2027-13-01T00:00"} {
		if _, err := Parse(bad, "UTC", now); err == nil {
			t.Errorf("%q was accepted", bad)
		}
	}
	if _, err := Parse("30m", "Mars/Olympus", now); err == nil {
		t.Error("unknown time zone was accepted")
	}
	if s, err := Parse("0 0 30 2 *", "UTC", now); err == nil {
		if _, ok := s.First(now); ok {
			t.Error("February 30 has a first occurrence")
		}
	}
}

func TestMissedOccurrences(t *testing.T) {
	due := at("2027-03-10T12:00:00Z")
	for _, tc := range []struct {
		name, text string
		late       time.Duration
		run        bool
		next       string
	}{
		{"on time", "every 1h", time.Second, true, "2027-03-10T13:00:00Z"},
		{"a little late", "every 1h", 20 * time.Minute, true, "2027-03-10T13:00:00Z"},
		{"too late for its period", "every 1h", 40 * time.Minute, false, "2027-03-10T13:00:00Z"},
		{"many missed, back on the rhythm", "every 1h", 5*time.Hour + 10*time.Minute, false, "2027-03-10T18:00:00Z"},
		{"daily, within two hours", "0 12 * * *", 110 * time.Minute, true, "2027-03-11T12:00:00Z"},
		{"daily, after two hours", "0 12 * * *", 3 * time.Hour, false, "2027-03-11T12:00:00Z"},
		{"once", "2027-03-10T12:00", time.Minute, true, ""},
		{"once, long ago", "2027-03-10T12:00", 5 * time.Hour, false, ""},
	} {
		s, err := Parse(tc.text, "UTC", due.Add(-time.Hour))
		if err != nil {
			t.Fatal(err)
		}
		run, next, note := s.Decide(due, due.Add(tc.late))
		if run != tc.run || (note == "") != run {
			t.Errorf("%s: run %v, note %q", tc.name, run, note)
		}
		if got := next; (got == nil) != (tc.next == "") || (got != nil && !got.Equal(at(tc.next))) {
			t.Errorf("%s: next %v, want %s", tc.name, got, tc.next)
		}
	}
}

func TestDaylightSaving(t *testing.T) {
	now := at("2027-03-13T12:00:00Z") // New York changes on 2027-03-14
	s, err := Parse("0 9 * * *", "America/New_York", now)
	if err != nil {
		t.Fatal(err)
	}
	first, _ := s.First(now)
	second, _ := s.next(first, first)
	if !first.Equal(at("2027-03-13T14:00:00Z")) || !second.Equal(at("2027-03-14T13:00:00Z")) {
		t.Errorf("occurrences %s and %s", first.UTC(), second.UTC())
	}
}
