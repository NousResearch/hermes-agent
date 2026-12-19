# Golden parity fixtures

Each fixture is a UTF-8 JSON object with these fields:

- `upstream_sha`: the full pinned source revision recorded by that fixture.
- `family`: the stable fixture family identifier.
- `description`: a short statement of the covered contract.
- `cases`: an ordered array of case records. Every record has a unique `name`.

The 9 checked-in fixture families are:

- `mask_response_size_phrases`
- `session_rules_wire_strings`
- `locale_catalog_keys`
- `locale_tui_overlay_keys`
- `project_verify_contract`
- `slack_socket_contract`
- `a2a_jsonrpc_contract`
- `telegram_media_contract`
- `storage_wal_dedupe_contract`

Masking cases contain `input` and `expected` strings. Continuation cases contain `expected` wire strings in contract order. Locale cases contain `top_level_key_count`, `top_level_keys`, `flattened_key_count`, `flattened_keys`, and `required_shared_keys`. Locale key arrays are sorted and duplicate-free; each count equals the corresponding array length.

Run the golden checks with:

```sh
cargo test -p hermes-core -p hermes-providers -p hermes-terminal -p hermes-storage -p hermes-gateway --locked
```

Fixtures use only fixed inputs from the pinned revision. Generation and evaluation must not use network access, wall-clock time, random values, or environment-dependent data. Any future seeded input must use a fixed seed. Set-like arrays are sorted, contract arrays preserve their specified order, and repeated evaluation must produce byte-identical results. The Rust tests consume the JSON directly and require no additional language runtime.
