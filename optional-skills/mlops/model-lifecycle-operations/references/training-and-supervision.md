# Training data, backends and supervision

## Reviewed artifact contract

Require reviewed, redacted data, explicit model/configuration, and a manifest before execution. Record source session/task/model provenance and dataset hashes; split by session/task to prevent adjacent-turn leakage. Exclude benchmark answers. Scan for keys, cookies, authorization material, passwords, private keys, and sensitive tool output; manually review uncertain cases.

Normalize tool definitions into the training format and render with the exact tokenizer/chat template. Measure token lengths before setting context. Preserve assistant/tool boundaries and prompt masking only when boundaries are reliable. A serialized text baseline can be used while structured tool schemas are being normalized, but it is not evidence of correct tool-use training.

## Backend selection

Use an isolated environment and verify current runtime/model support rather than assuming a particular trainer excludes a device. For an explicitly interactive desktop experiment, begin with a tiny curated dataset, adapter-only training, short context, modest batch, and narrow held-out target. Check current command help before running. Do not treat exploratory bounds as safety guarantees.

Reject unattended desktop-GPU training unless the platform has a verified supervisor and resource-control strategy; lowering context does not guarantee desktop responsiveness. Use an approved remote worker for unattended or larger jobs. Verify current managed-training API/model/pricing before use. Begin with supervised fine-tuning; preference optimization requires chosen/rejected pairs, while policy optimization requires a reproducible environment and reward/evaluation harness. Infrastructure does not replace dataset quality.

Each backend consumes the same reviewed manifest and emits a checkpoint/adapter, metrics, provenance, logs, and explicit terminal status. Verify remote upload and completed output before returning an artifact reference. Keep promotion and live-service restart outside the training job.

## Durable lifecycle

Before launch, persist a manifest containing job ID, approved host/GPU, command, model/dataset hashes, tracking run ID, log path, supervisor identity, heartbeat path, and state. Admit only with sufficient disk/memory and safe temperature; reject concurrent ownership of the same accelerator unless the policy explicitly allows it.

Use a durable queue/service, an exclusive resource lock held for the whole job, and a separate process group. Enforce wall-clock timeout with TERM grace/KILL escalation, and CPU/host-memory limits where supported. GPU monitoring is proactive, not an absolute isolation guarantee. An independent watchdog checks step heartbeat, loss/resource readings, descendants, log growth, and deadline; stop for stalled progress, excess resources, or orphan descendants.

Finalize on every exit: terminate the process group including workers, release locks, save exit code/state, and reconcile tracking state. Client/session loss must not orphan a raw trainer or leave a tracking run falsely active. The caller observes/cancels by durable job ID.

## Acceptance gates

Test that client cancellation kills descendants; client loss leaves the supervisor able to finish/clean up; stale heartbeat terminates within bounds; a conflicting job is rejected; failure releases locks and marks tracking failed; timeout leaves no descendants; and success has a verified checkpoint, logs, metrics, manifest, and tracking terminal state. Read back tracking state/metrics rather than assuming environment variables target the intended service.

## Upstream references

- [MLX-LM LoRA guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- [TRL documentation](https://huggingface.co/docs/trl/index)
- [Modal GPU guide](https://modal.com/docs/guide/gpu)
