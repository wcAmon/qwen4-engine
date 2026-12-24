#!/bin/bash
# 參考對照:tests/ref.sh A:1 A:4rm B:4@600 ...
D=$(cd "$(dirname "$0")/.." && pwd); R=${Q4_REF:-$D/tests/ref}   # 含逐層傾印的完整參考輸出可用 tests/ref/hf_ref.py 重新產生
exec "$D/build/t_ref" "$HOME/models/qwen4-35b-a3b-nvfp4" "$HOME/models/qwen4-35b-a3b-gb10" "$R" "$@"
