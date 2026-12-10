# Real llama-bench output, NOT Vulkan, NOT a study measurement

Captured on 2026-12-10 to check the parsers against the real output format of llama.cpp
commit 1715275 (tag v1.1.0). It is used by the tests as a **negative** case: the pipeline must
refuse it as a Vulkan GPU result (its backend is CUDA).

| Item | Value |
|---|---|
| Hardware | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) — **not one of the three study GPUs** |
| Host | WSL2, Debian GNU/Linux 13 (trixie), kernel 6.6.114.1-microsoft-standard-WSL2, NVIDIA Windows driver 610.91 |
| Engine | llama.cpp 1715275, **CUDA** build (`GGML_CUDA=ON`), not the Vulkan build of this study |
| Model | qwen2.5-0.5b-instruct-q4_k_m.gguf, SHA-256 `74a4da8c…a9db` (verified) |
| Command | `llama-bench -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf -p 512 -n 128 -r 5 -b 2048 -ub 512 -t 8 -ngl 999 -dev CUDA0 -o json -v` (no `-fa`: default `auto`, JSON `flash_attn = -1`) |

Files: `stdout.json` (complete, unmodified), `exit_code.txt`, `stderr-excerpt.log` (the 13
device/offload/buffer lines of the 339 KB verbose log, selected with `grep -E`; the full log
had SHA-256 `f8b455b1…aedae` and was not published).

Observation used in protocol.md: the first pp repetition was about half the speed of the
others (11 439 vs ~22 400 tok/s) despite llama-bench's warm-up run; medians are therefore
reported next to means.
