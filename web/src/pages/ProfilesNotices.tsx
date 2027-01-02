import { Check } from "lucide-react";
import { Badge } from "@nous-research/ui/ui/components/badge";
import { Card, CardContent } from "@nous-research/ui/ui/components/card";
import { useI18n } from "@/i18n";
import type { ActiveProfileInfo } from "@/lib/api-profiles";
import type { UnfinishedProfileDelete } from "@/lib/api-profiles";

/** Which profile new sessions use, and the profile this dashboard serves when that differs. */
export function ActiveProfileBanner({ info, label }: { info: ActiveProfileInfo | null; label: string }) {
  if (!info) return null;
  return (
    <Card>
      <CardContent className="flex flex-wrap items-center gap-x-4 gap-y-1 py-3 text-xs">
        <span className="flex items-center gap-2 text-muted-foreground">
          <Check className="h-3.5 w-3.5 text-success" />

          <span>
            {label}:{" "}
            <span className="font-medium text-foreground">{info.active}</span>
          </span>
        </span>

        {info.current !== info.active && (
          <span className="font-mono text-muted-foreground/80">({info.current})</span>
        )}
      </CardContent>
    </Card>
  );
}

/** Profiles whose delete did not finish: hidden from the list, but their files remain. The backend's
 *  message names the CLI command that finishes the delete or keeps the profile. */
export function UnfinishedDeletesNotice({ items }: { items?: UnfinishedProfileDelete[] }) {
  const { t } = useI18n();
  if (!items?.length) return null;
  return (
    <Card>
      <CardContent className="flex flex-col gap-2 py-3 text-xs" role="status">
        {items.map((u) => (
          <div key={u.name} className="flex min-w-0 flex-col gap-1 break-words">
            <span className="flex flex-wrap items-center gap-2">
              <Badge tone="warning">{t.profiles.unfinishedDelete ?? "Delete did not finish"}</Badge>
              <span className="font-medium text-foreground">{u.name}</span>
            </span>
            <span className="text-muted-foreground">{u.message}</span>
          </div>
        ))}
      </CardContent>
    </Card>
  );
}
