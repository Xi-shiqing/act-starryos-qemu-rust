#!/usr/bin/env bash
# 在 StarryOS/QEMU(riscv64) 上跑纯 Rust 推理，依次对多帧判向。
# 用法: ./scripts/run_qemu.sh [frame1.jpg frame2.jpg ...]   (guest 内相对 /root/proj57-act/data/)
# 说明: StarryOS shell 无 sleep 二进制，用 python 按时序把命令喂给 qemu stdin；
#       102MB 模型在 TCG 下加载约 2-3 分钟/帧，QEMU 内存给 2G。
set -euo pipefail

STARRY=${STARRY:-/root/OScompetition/repos/StarryOS}
KERNEL=${KERNEL:-$STARRY/StarryOS_riscv64-qemu-virt.bin}
DISK=${DISK:-$STARRY/make/disk.img}
MODEL=${MODEL:-models/act_clean_fp16w.onnx}
WAIT=${WAIT:-240}
FRAMES=("${@:-frame_000227.jpg frame_000000.jpg}")

FEED=$(mktemp --suffix=.py)
cat > "$FEED" <<PYEOF
import sys, time
def emit(s,w): sys.stdout.write(s); sys.stdout.flush(); time.sleep(w)
frames = "${FRAMES[*]}".split()
emit("", 18)
emit("cd /root/proj57-act\n", 1)
for f in frames:
    emit("echo ==RUN_%s==\n" % f, 1)
    emit("bin/act_rust --model ${MODEL} --image data/%s --state 0 0\n" % f, ${WAIT})
emit("echo ==ALL_DONE==\n", 5)
PYEOF

pkill -9 -f qemu-system-riscv64 2>/dev/null || true
python3 "$FEED" | qemu-system-riscv64 -m 2G -smp 1 -machine virt -bios default \
  -kernel "$KERNEL" \
  -device virtio-blk-pci,drive=disk0 -drive id=disk0,if=none,format=raw,file="$DISK" \
  -nographic
rm -f "$FEED"
