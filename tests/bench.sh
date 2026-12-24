#!/bin/bash
# 逐階段剖析:tests/bench.sh <起始位置> [重複]
D=$(cd "$(dirname "$0")/.." && pwd); R=${Q4_REF:-$D/tests/ref}
exec "$D/build/t_bench" "$HOME/models/qwen4-35b-a3b-nvfp4" "$HOME/models/qwen4-35b-a3b-gb10" "$R/B.ids" "$@"
