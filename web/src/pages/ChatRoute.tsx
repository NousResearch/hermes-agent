import { useSearchParams } from "react-router";
import { LiveSessionView } from "@/components/LiveSessionView";
import ChatPage from "./ChatPage";

export default function ChatRoute({ isActive }: { isActive: boolean }) {
  const [params] = useSearchParams();
  const liveSessionId = params.get("live")?.trim();
  // Live view must never mount the writable PTY.
  return liveSessionId
    ? <LiveSessionView sessionId={liveSessionId} isActive={isActive} />
    : <ChatPage isActive={isActive} />;
}
