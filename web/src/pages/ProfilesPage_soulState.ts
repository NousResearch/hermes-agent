import { useCallback, useRef, useState } from "react";
import { api } from "@/lib/api";
import { errorMessage } from "@/lib/api-error";
import { useI18n } from "@/i18n";

type ShowToast = (message: string, kind: "success" | "error") => void;

/** SOUL.md editor state for the Profiles page.
 *
 *  `unread` is set from the moment a read starts until it succeeds: while it
 *  is set the editor and Save are disabled, because saving the empty
 *  placeholder would overwrite a SOUL.md we never read (a 500 on GET — e.g.
 *  an unreadable file — used to leave an editable empty box whose Save wiped
 *  the persona). */
export function useSoulEditor(showToast: ShowToast, onSaved: () => void) {
  const { t } = useI18n();
  const [text, setText] = useState("");
  const [saving, setSaving] = useState(false);
  const [unread, setUnread] = useState(false);
  const [readError, setReadError] = useState<string | null>(null);
  // Identifies the latest SOUL request, so a late response (from another profile,
  // or an earlier open of this one) never changes the editor on screen.
  const activeRequest = useRef<symbol | null>(null);

  const load = useCallback(
    async (name: string) => {
      setText("");
      setUnread(true);
      setReadError(null);
      const request = Symbol(name);
      activeRequest.current = request;
      try {
        const soul = await api.getProfileSoul(name);
        if (activeRequest.current === request) {
          setText(soul.content);
          setUnread(false);
        }
      } catch (e) {
        if (activeRequest.current === request) {
          setReadError(errorMessage(e));
          showToast(`${t.status.error}: ${errorMessage(e)}`, "error");
        }
      }
    },
    [showToast, t.status.error],
  );

  const save = async (name: string) => {
    if (unread) return;
    setSaving(true);
    try {
      await api.updateProfileSoul(name, text);
      showToast(`${t.profiles.soulSaved}: ${name}`, "success");
      activeRequest.current = null;
      onSaved();
    } catch (e) {
      showToast(`${t.status.error}: ${errorMessage(e)}`, "error");
    } finally {
      setSaving(false);
    }
  };

  const forget = useCallback(() => {
    activeRequest.current = null;
  }, []);

  return { text, setText, saving, unread, readError, load, save, forget };
}
