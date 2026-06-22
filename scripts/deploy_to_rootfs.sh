#!/usr/bin/env bash
# 用 debugfs 把纯 Rust 静态二进制 + 干净 fp32 模型 + 测试图写入 StarryOS 的 ext4 rootfs 镜像。
# 二进制完全静态(riscv64-musl, -no-pie)，无任何外部 .so 依赖。
set -euo pipefail

IMG=${IMG:-/root/OScompetition/repos/StarryOS/make/disk.img}
BIN=${BIN:-target/riscv64gc-unknown-linux-musl/release/act_rust}
MODEL=${MODEL:-model/act_clean_fp16w.onnx}
FRAMES=${FRAMES:-"/tmp/realframes/frame_000000.jpg /tmp/realframes/frame_000227.jpg"}

# 先把 riscv 二进制 strip 一下（17M -> 11M）
STRIP=${STRIP:-/opt/riscv64-linux-musl-cross/bin/riscv64-linux-musl-strip}
TMPBIN=$(mktemp)
"$STRIP" -o "$TMPBIN" "$BIN"

CMDS=$(mktemp)
{
  echo "cd /root"
  echo "mkdir proj57-act proj57-act/bin proj57-act/models proj57-act/data"
  echo "write $TMPBIN proj57-act/bin/act_rust"
  echo "write $MODEL proj57-act/models/$(basename "$MODEL")"
  for f in $FRAMES; do echo "write $f proj57-act/data/$(basename "$f")"; done
} > "$CMDS"
debugfs -w -f "$CMDS" "$IMG"
rm -f "$CMDS" "$TMPBIN"
echo "Deployed into $IMG:/root/proj57-act"
