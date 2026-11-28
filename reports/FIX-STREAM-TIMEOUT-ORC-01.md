# ORC-01 — Timeout streaming & failover saat stall (STF-05, 28 Nov 2026)

## Status
Implementasi selesai di laptop Hermes; commit dibuat lokal. **Push GAGAL** — tidak ada kredensial GitHub di mesin ini (`git push` → `could not read Username for 'https://github.com'`; `gh` tidak terpasang; tidak ada `GH_TOKEN`/`GITHUB_TOKEN`/credential helper yang terisi). Tidak ada perubahan provider/.env/guard-proxy dan tidak ada aksi X.

## Perubahan
- Commit 1 `1970de27699` — mapping 403 guard-proxy (`agent/agent_runtime_helpers.py`, `agent/error_classifier.py`, `tests/agent/test_error_classifier_upstream_blocked.py`) terpisah rapi (3 file, +68).
- Commit 2 (lokal, belum push) — timeout stall streaming + failover (`agent/chat_completion_helpers.py`, `agent/chat_completion_stream_monitor.py`, `tests/agent/test_stream_stall_failover.py`, harness `run_orc01_e2e_failover.py`).
- Backup bertanggal disimpan di repo (`*.bak-403map-20261128`, `*.bak-streamstall-20261128-112800`) dan tidak di-stage.

## Regression yang diperbaiki
- `DEFAULT_STREAM_STALL_TIMEOUT = 90.0` **hanya** dipakai setelah `_first_chunk_seen = True` (chunk nyata pertama). Sebelum itu `_active_stale_timeout()` mengembalikan budget lama `_stream_stale_timeout`: 180s dasar, reasoning floor, 900s local. Jadi model loading / time-to-first-token tidak dibunuh 90 detik.
- `_resolve_stale_timeout()` tidak mengubah perilaku lama; hanya menyiapkan `_stream_stall_timeout` sebagai jendela antar-token.
- Monitor memanggil `_active_stale_timeout()` tiap poll, bukan konstanta langsung.

## Putus retry stream yang sama
- `_kill_stale_stream()` menyimpan `_stall_abort_error` (TimeoutError dengan marker `Provider stream stalled: ... aborting stalled stream`) dan menaruhnya di `result["error"]` sebelum `_cancel_current_stream_attempt("stream_stall_abort")`.
- `_handle_stream_error()` mengecek `_stall_abort_error` **paling awal** (stage 0): error transport akibat socket ditutup diganti verdict stall, `retry=False`, `_retry_after_drop` tidak dipanggil.
- Classifier `_by_message()` mendeteksi marker sebelum aturan timeout umum → `upstream_blocked`, `retryable=False`, `should_fallback=True`, `is_auth=False`, tanpa rotasi credential.

## Hasil uji (output asli tersimpan di transkrip sesi)
- `pytest -q tests/agent/test_stream_stall_failover.py tests/agent/test_error_classifier_upstream_blocked.py` → **13 passed in 18.17s**, exit 0 (terminal, `python.exe -B -m pytest`).
- Subset timeout murni dengan `HERMES_HOME=.../fixture-home` → 5 passed saat dijalankan sendiri.
- E2E failover: `run_orc01_e2e_failover.py` → `STALL_FAILOVER_OK elapsed=0.1392s from=milionseek to=commandcode/cc-bare`, exit 0. `try_activate_fallback()` produksi yang berjalan; hanya binding client / native-compaction yang di-stub agar tidak menyentuh kredensial nyata.
- Watchdog stall 90 detik tidak dijalankan 90 detik penuh di test; harness memakai 0.35s untuk membuktikan mekanisme cancel + clock reset (test hang & slow-live). Angka 90 detik adalah konfigurasi produksi.

## Yang belum selesai
- Push ke remote GitHub (butuh PAT / `gh auth login` dari Besmart; token jangan dikirim ke chat).
- Verifikasi harness `run_fix403_tests_post.py` di scratch sudah dipakai ulang — verifier lama masih ada, tapi mapping 403 sudah dibuktikan lewat pytest 8+3 tes hijau, jadi warning tidak menggantung.
