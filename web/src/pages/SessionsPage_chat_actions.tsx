import { Button } from "@nous-research/ui/ui/components/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@nous-research/ui/ui/components/dialog";
import { Eye, Play } from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router";
import { useI18n } from "@/i18n";
import type { SessionInfo } from "@/lib/api";
import { shouldConfirmResumeOwnership } from "@/lib/session-ownership";

export function SessionChatActions({ session }: { session: SessionInfo }) {
  const { t } = useI18n();
  const navigate = useNavigate();
  const [handoffOpen, setHandoffOpen] = useState(false);
  const liveViewLabel = t.sessions.liveView ?? "Live view";
  const resumeWritableHint =
    t.sessions.resumeWritableHint ?? "Starts a writable TUI runtime — not a live gateway viewer";

  const openChat = (action: "live" | "resume") => {
    const params = new URLSearchParams({ [action]: session.id });
    if (session.profile) params.set("profile", session.profile);
    setHandoffOpen(false);
    void navigate(`/chat?${params}`);
  };

  return (
    <>
      <Button
        ghost
        size="icon"
        className="text-muted-foreground hover:text-foreground"
        aria-label={liveViewLabel}
        title={t.sessions.liveViewReadOnlyHint ?? "Read-only live view of persisted turns (no TUI)"}
        onClick={(event) => {
          event.stopPropagation();
          openChat("live");
        }}
      >
        <Eye />
      </Button>
      <Button
        ghost
        size="icon"
        className="text-muted-foreground hover:text-success"
        aria-label={t.sessions.resumeInChat}
        title={`${t.sessions.resumeInChat} — ${resumeWritableHint}`}
        onClick={(event) => {
          event.stopPropagation();
          if (shouldConfirmResumeOwnership(session)) setHandoffOpen(true);
          else openChat("resume");
        }}
      >
        <Play />
      </Button>
      <Dialog open={handoffOpen} onOpenChange={setHandoffOpen}>
        <DialogContent onClick={(event) => event.stopPropagation()}>
          <DialogHeader>
            <DialogTitle>{t.sessions.resumeOwnershipTitle ?? "Take ownership of this session?"}</DialogTitle>
            <DialogDescription>
              {t.sessions.resumeOwnershipDescription ??
                "This session still looks active on a messaging gateway. Resume starts a separate writable TUI and can create a second writer. Prefer Live view to watch without taking ownership."}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter className="gap-2">
            <Button outlined onClick={() => openChat("live")}>{liveViewLabel}</Button>
            <Button outlined onClick={() => setHandoffOpen(false)}>{t.common.cancel}</Button>
            <Button onClick={() => openChat("resume")}>{t.sessions.resumeInChat}</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
