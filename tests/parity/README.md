# Golden parity fixtures

Each fixture is a UTF-8 JSON object with these fields:

- `upstream_sha`: the full pinned source revision `2c772fda02709747d85929a7cde7559b9e8b3d20`.
- `family`: the stable fixture family identifier.
- `description`: a short statement of the covered contract.
- `cases`: an ordered array of case records. Every record has a unique `name`.

Masking cases contain `input` and `expected` strings. Continuation cases contain `expected` wire strings in contract order. Locale cases contain `top_level_key_count`, `top_level_keys`, `flattened_key_count`, `flattened_keys`, and `required_shared_keys`. Locale key arrays are sorted and duplicate-free; each count equals the corresponding array length.

Run the golden checks with:

```sh
cargo test -p hermes-core -p hermes-providers --locked --test parity_golden
```

Fixtures use only fixed inputs from the pinned revision. Generation and evaluation must not use network access, wall-clock time, random values, or environment-dependent data. Any future seeded input must use a fixed seed. Set-like arrays are sorted, contract arrays preserve their specified order, and repeated evaluation must produce byte-identical results. The Rust tests consume the JSON directly and require no additional language runtime.
