# gui-owl-local

Fast, local, zero-PyTorch desktop computer-use agent built on [lymvista/DeskDive](https://github.com/lymvista/DeskDive) v0.5.2 (`MIT OR Apache-2.0`) and extended with the **GUI-Owl-1.5-4B V3** grounding stack by **Shlok Bendkule**.

## Verified ScreenSpot-v2 Results (Zero-Shot, Never Trained On)

Trained from `mPLUG/GUI-Owl-1.5-4B-Instruct` for `2,272` steps (`10.5 h`, `36,352` samples) on free Kaggle 2×T4 FP16 with a **`2.52 MiB`** (`2,643,228` B, `660,481` params) zero-PyTorch `NumpyBilinearPointerHead` (`weights/best_pointer_head.npz`):

| Split / Bucket | Stage-1 (`960×512`) | 2-Stage ZoomClick (`960×512 → 512×512`) | Samples |
| :--- | :---: | :---: | :---: |
| **Full ScreenSpot-v2** | `74.92%` | **`86.56%`** (`+11.64%`) | `n=1,272` |
| **Desktop Subset (Best Eval)** | `83.5%` | **`93.0%`** | `n=200` |
| Windows Text (full) | — | **`93.75%`** | full split |
| Windows Icon (full) | — | **`90.48%`** | full split |
| macOS Text (full) | — | **`95.24%`** | full split |
| macOS Icon (full) | — | `79.37%` | full split |
| GitLab / Shop Text (full) | — | `95.45%` / `94.62%` | full split |
| iOS Text / Icon (full) | — | `95.65%` / `79.00%` | full split |
| Android Text / Icon (full) | — | `91.67%` / `84.62%` | full split |

Full training curves and per-bucket receipts live in [`benchmarks/screenspot_v2_summary.json`](benchmarks/screenspot_v2_summary.json) and [`benchmarks/eval_history.json`](benchmarks/eval_history.json).

## 3-Step Consumer Quickstart

1. **Build DeskDive (Rust 1.89 single binary `< 25 MiB`)** and check OS permissions:
   ```sh
   cargo build --release
   ./target/release/deskdive self-check
   ```
2. **Copy `deskdive.gui-owl.toml`** to `~/.config/deskdive/config.toml` (Linux/macOS) or `%APPDATA%\deskdive\config.toml` (Windows):
   ```toml
   version = 1
   [routing]
   motor = "gui-owl"
   [providers.gui-owl]
   kind = "openai-grounding"
   endpoint = "http://127.0.0.1:8001/v1/chat/completions"
   model = "gui-owl-1.5-4b-pointer"
   [control]
   grounding_space = "norm1000"
   grounding_refine = "never"
   ```
3. **Start the zero-PyTorch pointer server** with the trained `2.52 MiB` head (requires `llama.cpp` patched with `patches/llama-cb-eval-result-norm.patch` serving `:8080`):
   ```sh
   pip install numpy pillow fastapi uvicorn
   python -m engine.gui_owl.server --host 127.0.0.1 --port 8001 \
     --llama-url http://127.0.0.1:8080 --d-model 2560 \
     --pointer-npz weights/best_pointer_head.npz
   ```

## Architecture

| Subsystem | Path | Role |
| :--- | :--- | :--- |
| Pointer & ZoomClick Server | `engine/gui_owl/pointer_head.py`, `server.py` | Zero-PyTorch `660,481`-param bilinear head + 2-stage ZoomClick + axial entropy routing |
| VirtualDesk & UIPI Guard | `src/desktop/win32/virtual_desk.rs` | Negative-X multi-monitor `SendInput` & fail-closed elevation guard |
| CoAct-1 CaMeL Sandbox | `src/control/coact_sandbox.rs` | Taint lattice, fail-closed allowlist, AppContainer & seccomp-BPF containment |
| CRLEM-v2 UI-FSM | `src/control/ui_fsm.rs` | Full-key deterministic UI state cache & fail-closed untrusted JSONL loader |
| Atomic Manifest Store | `engine/gui_owl/living_manifest.py` | SHA-256 `LLIVPMF1` quarantine -> smoke gate -> compact -> rollback |
| `llama.cpp` Norm Tap | `patches/llama-cb-eval-result-norm.patch` | Exports exact `result_norm` hidden states via `/v1/result_norm` |

## Reproduce Training & GGUF Quantization (Free Kaggle 2×T4)

```sh
PYTHONPATH=. pytest -v engine/gui_owl/test_gui_owl.py
python kaggle/train_v2p_2xt4.py --dry-run
python kaggle/quant_pqbawsc.py --self-test
kaggle kernels push -p kaggle        # 10.5h 2xT4 FP16 training + ScreenSpot-v2 eval
kaggle kernels push -p kaggle_quant  # FP16 merge + Q4_K_M / Q8_0 GGUF packaging
```

## License & Author

Dual-licensed under **`MIT OR Apache-2.0`** (`LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`). Built on `lymvista/DeskDive` v0.5.2. GUI-Owl-1.5-4B V3 grounding architecture, training, and quantization pipeline authored by **Shlok Bendkule**.
