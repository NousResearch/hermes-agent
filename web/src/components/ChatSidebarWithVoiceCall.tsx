/** The chat side panel's model box with the voice call card above it — one element for the wide rail and the mobile sheet. */

import type { ComponentProps } from "react";

import { ChatSidebar } from "@/components/ChatSidebar";
import { VoiceCallCard } from "@/components/VoiceCallCard";

export function ChatSidebarWithVoiceCall(props: ComponentProps<typeof ChatSidebar>) {
  return (
    <>
      <VoiceCallCard profile={props.profile} />
      <ChatSidebar {...props} />
    </>
  );
}
