import { ConfirmDialog } from "@/components/ConfirmDialog";
import type { ModelConfirmation } from "@/lib/api-aux";

interface ModelConfirmDialogProps {
  confirmation: ModelConfirmation | null;
  loading: boolean;
  onCancel(): void;
  onConfirm(): void;
}

export function ModelConfirmDialog({ confirmation, loading, onCancel, onConfirm }: ModelConfirmDialogProps) {
  return (
    <ConfirmDialog
      open={!!confirmation}
      title={confirmation?.confirm_title || "Model Selection Warning"}
      description={confirmation?.confirm_message || confirmation?.warning}
      destructive
      confirmLabel="Switch anyway"
      cancelLabel="Cancel"
      loading={loading}
      onCancel={onCancel}
      onConfirm={onConfirm}
    />
  );
}
