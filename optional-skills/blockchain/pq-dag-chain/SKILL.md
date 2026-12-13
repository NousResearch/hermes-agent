---
name: pq-dag-chain
description: Post-quantum Layer-1 blockchain MCP integration (NIST ML-DSA-44, WOTS+ fallback, signature-pruned Uncertified DAG, and BLAKE3 audit anchoring).
version: 0.1.0
author: salch-cred
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [Blockchain, Post-Quantum, Cryptography, MCP, DAG, Rust, ML-DSA]
    related_skills: []
---

# pq-dag-chain Post-Quantum Blockchain Skill

Interact with **pq-dag-chain**, a Rust post-quantum Layer-1 prototype combining **NIST FIPS 204 (`ML-DSA-44`)** signatures, **hash-based WOTS+** fallback, **edge signature pruning**, **Uncertified DAG** consensus, and **parallel object-centric execution** over **MCP (`stdio`)**.

Source repository: https://github.com/salch-cred/pq-dag-chain

---

## When to Use

- User wants a quantum-safe (`ML-DSA-44`) wallet or agent identity
- User wants to send high-speed, signature-pruned transfers between agents
- User wants to anchor a tamper-proof `BLAKE3` hash of a skill, memory, or audit log on-chain
- User wants to query account balances, DAG height, or the current `BLAKE3` state root

---

## Prerequisites

1. **Rust toolchain** (`cargo` / `rustc`).
2. Build the MCP binary from https://github.com/salch-cred/pq-dag-chain:

```bash
git clone https://github.com/salch-cred/pq-dag-chain.git
cd pq-dag-chain
cargo build --release
```

3. Register the MCP server in Hermes (`~/.hermes/mcp.json` or your MCP config):

```json
{
  "mcpServers": {
    "pq-dag-chain": {
      "command": "/path/to/pq-dag-chain/target/release/pq-dag-chain",
      "args": ["--mcp"]
    }
  }
}
```

---

## Available MCP Tools

Once connected, Hermes loads 4 tools under the `mcp__pq-dag-chain__*` namespace:

1. **`pq_create_wallet`** — Generate a NIST FIPS 204 `ML-DSA-44` wallet (`name`, optional `initial_balance`).
2. **`pq_transfer`** — Sign a transfer with `ML-DSA-44`, verify & fold at the edge (pruning raw ~2.4 KB signatures), finalize through `UncertifiedDag`, and execute in `ParallelExecutor` (`from_wallet`, `to_address`, `amount`).
3. **`pq_anchor_hash`** — Hash any skill, memory, or output with `BLAKE3` and anchor it on-chain (`label`, `data`).
4. **`pq_get_state`** — Query balance, total supply, DAG round/chain length, and `BLAKE3` state root (`address` optional).
