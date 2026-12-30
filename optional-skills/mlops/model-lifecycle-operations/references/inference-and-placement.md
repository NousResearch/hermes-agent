# Inference and compute placement

## Exact model snapshot

Resolve a model ID to an immutable revision using the model registry's authoritative API or CLI. Record the revision and artifact hashes; a cache reference or dry-run file inventory is not revision evidence. Check sharded-weight manifests and preserve matching caches.

Use an isolated environment with versions compatible with the model and backend. Load the exact snapshot in a fresh process where practical, and run offline when the complete artifacts are available. Inspect the model's actual chat template and tool parser; add vision/audio dependencies only if the task requires them. Verify process identity, listener, model ID, generation output, and any required embedding/vision/tool behavior.

## Placement and resource checks

Use a backend supported by the actual host/runtime. Native platform accelerators, CUDA, and guest/container GPU paths are different backends; do not infer passthrough from a device node. Verify framework/backend and a representative workload. A narrow authenticated inference API is safer than exposing arbitrary host execution; enforce model/path allowlists, cancellation, deadlines, and concurrency limits.

Check disk, weights, KV cache, projectors, buffers, host memory, accelerator memory, and co-resident workloads before loading. For Apple Silicon, include physical/peak footprint, memory pressure and swap rather than RSS alone. For edge devices, measure available memory, accelerator frequency, temperature and power during realistic workload. Treat initial context/batch/slot settings as hypotheses and change one variable at a time.

Read deployment concurrency policy before adding a second model. After an authorized service switch, verify the previous process exited before starting the replacement. Prefer on-demand serving with measured idle unload for occasional use; state clearly when a server is only session-managed rather than durable.

## Containers and remote boundaries

Discover runtime readiness, context, VM allocation/disk, and guest drivers. Verify supported device exposure and actual acceleration. Keep mounts, persistence, credentials, and network scope narrow; avoid privileged mode, host PID/network, and broad host mounts unless specifically required and approved. Forward only required tokens. Any reachable host service must authenticate and expose bounded inference only.

## Upstream references

- [MLX-LM](https://github.com/ml-explore/mlx-lm)
- [Hugging Face Hub model API](https://huggingface.co/docs/hub/api)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Docker GPU support](https://docs.docker.com/compose/how-tos/gpu-support/)
