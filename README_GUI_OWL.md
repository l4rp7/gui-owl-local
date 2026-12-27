# gui-owl-local

Fast, locally runnable desktop computer-use agent forked from [lymvista/DeskDive](https://github.com/lymvista/deskdive) v0.5.2 (MIT OR Apache-2.0) and extended with the GUI-Owl-1.5-4B V3 stack by **Shlok Bendkule**.

## V3 Subsystems Built on DeskDive v0.5.2
- **Per-Monitor v2 VirtualDesk & UIPI Guard** (`src/desktop/win32/virtual_desk.rs`): Negative-X multi-monitor `SendInput` (`MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK`), ZoomClick inverse projection, DPI-adaptive token budgets (`480–880` tokens), and `TokenElevation` + `TokenIntegrityLevel` fail-closed UIPI guard.
- **CoAct-1 CaMeL Sandbox & AppContainer Launcher** (`src/control/coact_sandbox.rs`): Taint lattice (`TrustedUser` vs `UntrustedExternal`), fail-closed allowlist with lexical `..` normalization, zero-capability Windows AppContainer + Job Object containment over `PIPE_REJECT_REMOTE_CLIENTS` named pipe.
- **CRLEM-v2 Deterministic UI-FSM** (`src/control/ui_fsm.rs`): Keyed strictly on `(app_id, target_subtree_role, accessible_name, semantic_ancestor_path)` with full-key equality check, 6 Playwright actionability preconditions, post-action ARIA/URL diff quarantine, and `from_jsonl_untrusted` fail-closed loader.
- **GUI-Owl Pointer & 2-Stage ZoomClick Server** (`engine/gui_owl/`, `patches/llama-cb-eval-result-norm.patch`): Zero-PyTorch `NumpyBilinearPointerHead` + optional PyTorch `BilinearPointerHead` (`660,481` params), `960x512` (480 tok) -> `512x512` (256 tok) ZoomClick, normalized axial entropy `[0, 2]` + SafeGround uncertainty routing (`FAST_POINTER` vs `REFLECT_COT`), and DeskDive-compatible `/v1/chat/completions` grounder (`deskdive.gui-owl.toml`).
- **libliving v1.1.1 Atomic Manifest & Rollback** (`engine/gui_owl/living_manifest.py`): Single SHA-256-pinned `LLIVPMF1` bundle with `quarantine_update -> run_smoke_gate -> living_compact` and atomic `checkout(commit_id)` rollback.
- **Free Kaggle 2×T4 Training & PQ-BA-WSC Quantization** (`kaggle/train_v2p_2xt4.py`, `kaggle/quant_pqbawsc.py`, `kaggle/kernel-metadata.json`): Plain Python `device_map="balanced"` FP16 sharding, `L0–L31` frozen, rank-8 attention-only LoRA on `L32–L35`, detached `<ACTOR>` row `151,669`, V2P Fitts-Gaussian KL loss, SwiGLU `PQ-BA-WSC` (`d_ff=9728 = 38×256`, `max_err < 1e-6`), and mixed-precision `Q4_K_M` + `attn_q/k=q8_0` + `mmproj Q8_0`.

## Quick Verification
```bash
pytest -v engine/gui_owl/test_gui_owl.py
python kaggle/train_v2p_2xt4.py --dry-run
python kaggle/quant_pqbawsc.py --self-test
```

## Attribution & License
Built on `lymvista/DeskDive` v0.5.2 (dual-licensed MIT OR Apache-2.0). GUI-Owl V3 extensions authored by Shlok Bendkule.
