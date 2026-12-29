package permissions

import "testing"

func TestDecide(t *testing.T) {
	me := Principal{Permissions: []string{"p"}, Attended: true}
	alone := Principal{Permissions: []string{"p"}}
	for name, tc := range map[string]struct {
		r    Request
		want Verdict
	}{
		"read":                                {Request{Principal: me, Effect: Read}, Allow},
		"write asks":                          {Request{Principal: me, Effect: Write}, Ask},
		"write without anyone to ask":         {Request{Principal: alone, Effect: Write}, Deny},
		"user allowed the write":              {Request{Principal: alone, Effect: Write, Rule: Allow}, Allow},
		"user cannot pre-approve destruction": {Request{Principal: me, Effect: Destructive, Rule: Allow}, Ask},
		"destruction unattended":              {Request{Principal: alone, Effect: Destructive, Rule: Allow}, Deny},
		"user denied a read":                  {Request{Principal: me, Effect: Read, Rule: Deny}, Deny},
		"missing permission beats a rule":     {Request{Principal: me, Required: []string{"q"}, Effect: Read, Rule: Allow}, Deny},
		"risk hardens a rule":                 {Request{Principal: me, Effect: Write, Rule: Allow, Risk: Ask}, Ask},
		"risk cannot loosen":                  {Request{Principal: me, Effect: Write, Risk: Allow}, Ask},
		"hard block beats a rule":             {Request{Principal: me, Effect: Write, Rule: Allow, Risk: Deny}, Deny},
		"arguments that only read":            {Request{Principal: alone, Effect: Write, RiskFree: true}, Allow},
		"user asks even when harmless":        {Request{Principal: me, Effect: Write, RiskFree: true, Rule: Ask}, Ask},
	} {
		if d := Decide(tc.r); d.Verdict != tc.want || d.Reason == "" {
			t.Errorf("%s: %+v, want %s", name, d, tc.want)
		}
	}
}

func TestIntersectNeverAdds(t *testing.T) {
	if got := Intersect([]string{"a", "b", "b"}, []string{"b", "c"}); len(got) != 1 || got[0] != "b" {
		t.Errorf("got %v", got)
	}
}
