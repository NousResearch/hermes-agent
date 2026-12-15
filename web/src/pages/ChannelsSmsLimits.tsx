import { readSmsDraft, smsFields, smsLimitsEdit, type SmsDraft } from "@hermes/shared/sms-limits";
import { useState } from "react";
import { ChevronDown, ShieldCheck } from "lucide-react";
import { Badge } from "@nous-research/ui/ui/components/badge";
import { Button } from "@nous-research/ui/ui/components/button";
import { Input } from "@nous-research/ui/ui/components/input";
import { Label } from "@nous-research/ui/ui/components/label";
import { Spinner } from "@nous-research/ui/ui/components/spinner";
import { Switch } from "@nous-research/ui/ui/components/switch";

import { api } from "@/lib/api";
import { errorMessage } from "@/lib/api-error";
import { useI18n } from "@/i18n";

const labels = {
  monthly_cents: "Monthly budget ($)",
  reserve_cents: "Reserve ($)",
  warning_cents: "Log warning at ($)",
  segment_cents: "Cost per segment ($)",
  daily_segments: "Segments per day",
  burst_messages: "Messages per burst",
  burst_minutes: "Burst window (min)",
  duplicate_minutes: "Block repeats (min)",
};

const problems = {
  amount: "Use a USD amount with up to two decimals. Budget and segment cost must be positive.",
  count: "Enter a whole number from 1 to 100,000,000.",
  minutes: "Use whole minutes up to 1,440. Only the repeat window can be zero.",
  reserve: "Leave room for at least one segment.",
  warning: "Set the warning at or below the cutoff.",
};

interface EditorProps {
  initial: SmsDraft;
  saving: boolean;
  setSaving: (value: boolean) => void;
  onClose: () => void;
  onSaved: (summary: string) => void;
}

function LimitsEditor({ initial, saving, setSaving, onClose, onSaved }: EditorProps) {
  const { t } = useI18n();
  const [enabled, setEnabled] = useState(initial.enabled);
  const [values, setValues] = useState(initial.values);

  const [failure, setFailure] = useState("");
  const { errors, patch, cutoff } = smsLimitsEdit(initial, enabled, values);

  async function save() {
    if (saving || !patch) return;
    setSaving(true);
    setFailure("");
    try {
      await api.saveConfig(patch);
      onSaved(enabled ? `$${cutoff} cutoff · ${values.daily_segments} segments/day` : "Off");
    } catch (err) {
      setFailure(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <form
      className="grid gap-4 px-1 pt-3"
      onSubmit={(event) => { event.preventDefault(); void save(); }}
      noValidate
    >
      <div className="flex items-start justify-between gap-4">
        <div className="grid gap-1">
          <Label htmlFor="sms-limit-enabled">Limit outgoing SMS</Label>
          <p id="sms-limit-note" className="text-xs text-muted-foreground">
            Checks Twilio account usage before each send. Requires USD billing and +1 destinations.
            If usage is unavailable, sending stops.
          </p>
        </div>
        <Switch
          id="sms-limit-enabled"
          aria-label="Limit outgoing SMS"
          aria-describedby="sms-limit-note"
          checked={enabled}
          onCheckedChange={setEnabled}
          disabled={saving}
        />
      </div>
      {enabled && (
        <>
          <div className="grid grid-cols-1 gap-3 min-[380px]:grid-cols-2 lg:grid-cols-4">
            {smsFields.map(([key]) => (
              <div key={key} className="grid min-w-0 content-start gap-1.5">
                <Label htmlFor={`sms-${key}`}>{labels[key]}</Label>
                <Input
                  id={`sms-${key}`}
                  inputMode={key.endsWith("_cents") ? "decimal" : "numeric"}
                  value={values[key]}
                  className="text-base tabular-nums sm:text-xs"
                  disabled={saving}
                  aria-invalid={Boolean(errors[key])}
                  aria-describedby={errors[key] ? `sms-error-${key}` : undefined}
                  onChange={(event) => setValues({ ...values, [key]: event.target.value })}
                />
                {errors[key] && (
                  <span id={`sms-error-${key}`} className="text-xs text-destructive">{problems[errors[key]]}</span>
                )}
              </div>
            ))}
          </div>
          <div className="grid gap-1 border-l-2 border-primary bg-muted/40 px-3 py-2 text-xs">
            <output className="font-medium tabular-nums">
              {cutoff ? `Sending stops at $${cutoff} estimated usage` : "Check the highlighted limits"}
            </output>
            <p className="text-muted-foreground">
              The reserve leaves room for delayed charges. Twilio’s final bill can be higher.
              Daily and monthly limits reset at midnight UTC. Set the warning or repeat window to 0 to turn it off.
            </p>
          </div>
        </>
      )}
      {failure && <p role="alert" className="text-xs text-destructive">{failure}</p>}
      <div className="flex justify-end gap-2">
        <Button type="button" ghost size="sm" onClick={onClose} disabled={saving}>{t.common.cancel}</Button>
        <Button type="submit" size="sm" className="uppercase"
          disabled={saving || !patch} prefix={saving ? <Spinner /> : undefined}>
          {saving ? t.common.saving : "Save limits"}
        </Button>
      </div>
    </form>
  );
}

export function SmsLimits() {
  const [saving, setSaving] = useState(false);
  const [open, setOpen] = useState(false);
  const [initial, setInitial] = useState<SmsDraft | null>(null);
  const [failure, setFailure] = useState("");
  const [summary, setSummary] = useState("");

  async function toggle() {
    if (open) {
      setOpen(false);
      return;
    }
    setSummary("");
    setOpen(true);
    setInitial(null);
    setFailure("");
    try {
      const draft = readSmsDraft(await api.getConfig());
      if (!draft) throw new Error("Check send_limits in Settings before editing.");
      setInitial(draft);
    } catch (err) {
      setFailure(errorMessage(err));
    }
  }

  return (
    <div className="border-t border-border pt-3">
      <div className="flex flex-wrap items-center gap-2">
        <Button
          size="sm" ghost prefix={<ShieldCheck className="size-4" />}
          disabled={saving || (open && !initial && !failure)} aria-expanded={open} aria-controls="sms-limits" onClick={() => void toggle()}
        >
          Sending limits <ChevronDown className={open ? "size-3 rotate-180" : "size-3"} />
        </Button>
        {!open && summary && <Badge tone="secondary" role="status">Saved · {summary}</Badge>}
      </div>
      <div id="sms-limits" hidden={!open}>
        {open && (failure ? <p role="alert" className="text-xs text-destructive">{failure}</p>
          : initial ? <LimitsEditor initial={initial} saving={saving} setSaving={setSaving} onClose={() => setOpen(false)}
              onSaved={(value) => { setSummary(value); setOpen(false); }} />
          : <Spinner />)}
      </div>
    </div>
  );
}
