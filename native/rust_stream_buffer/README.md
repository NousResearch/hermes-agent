# Rust stream buffer

This crate is the first bounded native slice of the gateway refactor. It is an
optional `cdylib` used by `gateway.stream_consumer` for append-heavy storage of
the active stream text and complete turn ledger.

The Python gateway remains authoritative for session/profile identity,
authorization, queueing, rendering, transport delivery, and final-response
reconciliation. When the library is absent or rejects a write, the wrapper
continues with the equivalent Python backend.

## The two views

The buffer holds two independent byte views:

- **active** — the text on screen right now;
- **ledger** — the complete turn, including the text no longer on screen.

They are written separately on purpose. The gateway appends every delta to the
ledger, but only to the active view while the reply is still being shown: once
a reply is handed off as a file, the active view stops taking new text and the
ledger keeps the whole turn. `hermes_stream_buffer_append` therefore takes a
flag for the active view, so that rule stays one native call rather than a
read-modify-write in Python.

Each view carries a version counter. The gateway reads a view far more often
than it writes one, so an unchanged view must not be copied out of Rust again
for every read; the wrapper keeps the materialized string it already has until
the version says that view moved.

Build and verify from the repository root:

```bash
cargo fmt --manifest-path native/rust_stream_buffer/Cargo.toml -- --check
cargo test --locked --manifest-path native/rust_stream_buffer/Cargo.toml
cargo clippy --locked --manifest-path native/rust_stream_buffer/Cargo.toml --all-targets -- -D warnings
cargo build --release --locked --manifest-path native/rust_stream_buffer/Cargo.toml
```

Source checkouts load the platform library from the crate's `target/release`
or `target/debug` directories. Packaged-runtime discovery is intentionally
not enabled by this first slice; a future packaging change must add an explicit,
profile-safe candidate path and an artifact smoke test.
