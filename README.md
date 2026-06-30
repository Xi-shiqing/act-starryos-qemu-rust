# ACT 在 QEMU 上的推理 -- 用 Rust 复现

## 工作内容概览

```text
JPEG 图像 → 双线性缩放/归一化 → tract 推理 → 动作反归一化 → 左/右转判定
```

- **推理引擎**：Rust 的 [`tract`](https://github.com/sonos/tract)。
- **JPEG 解码**：Rust 的 `jpeg-decoder`。
- **产物**：交叉编译为 `riscv64gc-unknown-linux-musl` 完全静态二进制（`-no-pie`），可直接放进 StarryOS rootfs 运行。

| 产物 | 大小（约） |
| --- | --- |
| RISC-V 推理程序（strip 后） | 11 MB |
| 部署模型 `act_clean_fp16w.onnx` | 102 MB |

### 运行时内存占用

| 指标 | 实测值 |
| --- | --- |
| 单次推理峰值常驻内存（peak RSS） | 约 330 MB（实测 ~335 MB） |
| QEMU 分配内存（`-m`） | 2 GB |

> 峰值内存主要由模型权重构成：磁盘上的 fp16 权重（102 MB）在 tract 加载时展开为 fp32 参与计算，叠加输入张量与中间激活，单次推理峰值 RSS 稳定在 ~330 MB。实测用 `/usr/bin/time -v` 测得（多帧多次运行波动 < 1 MB）。QEMU 默认配 2 GB 内存，余量充足；实际 512 MB 即可容纳。

## 整体流程

```text
原始 PyTorch ACT 模型 (model.pt)
-> 导出干净 fp32 ONNX (infer_cvae=True，2 输入 image+state)
-> 权重转 fp16 瘦身 (194MB → 102MB)
-> Rust 实现：jpeg-decoder 解码 + 双线性预处理 + tract 推理 + 反归一化 + 符号判向
-> 交叉编译为 riscv64-musl 全静态二进制
-> debugfs 写入 StarryOS rootfs
-> 在 QEMU/StarryOS 中执行推理，输出左/右转
```

1. **模型**：从原始 checkpoint 导出干净 fp32（`tools/export_fp32_onnx.py`）。
2. **预处理**：解码 JPEG → 双线性缩放到 224×224 → ImageNet 归一化 → NCHW；state 归一化到 [-1,1]。
3. **推理**：`(image[1,1,3,224,224], state[1,2])` → tract → `action[1,8,3]`。
4. **后处理**：动作反归一化 → 取首步 → 按 `left_vel − right_vel` 的符号判向（正=右，负=左）。

## 已验证结果摘要

### StarryOS / QEMU 实测（官方两帧）

```text
frame_000227: left_vel=0.005431 right_vel=0.000229 diff=+0.005202 → decision=right
frame_000000: left_vel=-0.001441 right_vel=0.006956 diff=-0.008396 → decision=left
```

实测日志见 [`results/qemu_run_official_frames.txt`](results/qemu_run_official_frames.txt)。

### Rust 版 vs 原始 PyTorch 模型（全部 56 帧明确转向）

```text
逐帧方向一致率：     55/56 = 98.2%
diff 相关系数：      0.9965
diff 平均绝对差：    0.00045（最大 0.00279）
判向准确率 · PyTorch：47/56     判向准确率 · tract(Rust)：46/56
右转：19/19 = 100%
```

**Rust(tract) 移植与原始 PyTorch 模型效果一致**。完整逐帧明细见 [`results/accuracy_eval.md`](results/accuracy_eval.md)。

## 关键技术点

- **模型**：直接从原始 PyTorch checkpoint 导出 fp32 ONNX（`infer_cvae=True`，确定性推理，输入 image+state），再把权重转 fp16 把体积压到 102MB；tract 运行 fp32 图数值稳定、与原模型对齐。
- **判向**：不设死区（deadband=0），按 `left_vel − right_vel` 的符号判定——竞赛只考左右转、不考直行（"要求左转右转轮速相差明显即可"）。
- **预处理**：双线性缩放 + ImageNet 归一化与训练侧保持一致，保证推理数值与原模型对齐。
- 模型导出与逐帧校验详见 [`model/README.md`](model/README.md)。

## 构建与运行

### 演示复现命令

录制视频时可直接按下面顺序操作。先展示原模型/ONNX Runtime 参考结果，再展示 Rust/tract 版本部署到 QEMU + StarryOS 后的实测结果。本仓库这段用于证明 QEMU/StarryOS 跑通链路；完整 666 帧 QEMU 评测见 `/root/OScompetition/task2_rknn/README.md` 的 “QEMU + StarryOS 666 帧”。

```bash
cd /root/OScompetition/act-rust

# 1) 展示原模型导出后的 ONNX Runtime 参考结果
python3 tools/host_ort_reference.py /tmp/realframes/frame_000227.jpg model/act_clean_fp32.onnx
python3 tools/host_ort_reference.py /tmp/realframes/frame_000000.jpg model/act_clean_fp32.onnx

# 2) 展示 Rust/tract 与原始 PyTorch 模型的一致性评测
sed -n '1,25p' results/accuracy_eval.md

# 3) 构建 host 版本，证明 Rust 推理程序可编译
cargo build --release

# 4) 交叉编译到 StarryOS/QEMU 使用的 riscv64-musl 全静态二进制
cargo build --release --target riscv64gc-unknown-linux-musl
file target/riscv64gc-unknown-linux-musl/release/act_rust

# 5) 写入 StarryOS rootfs，并在 QEMU/StarryOS 中跑官方两帧
./scripts/deploy_to_rootfs.sh
./scripts/run_qemu.sh frame_000227.jpg frame_000000.jpg
```

QEMU 输出中应看到：

```text
frame_000227 ... diff=+0.005202 decision=right
frame_000000 ... diff=-0.008396 decision=left
```

已有实测日志也可直接展示：

```bash
cd /root/OScompetition/act-rust
cat results/qemu_run_official_frames.txt
sed -n '1,25p' results/accuracy_eval.md
```

```bash
# host (x86) 验证
cargo build --release
./target/release/act_rust --image <frame.jpg> --state 0 0

# 交叉编译到 StarryOS (riscv64-musl 全静态)
cargo build --release --target riscv64gc-unknown-linux-musl
file target/riscv64gc-unknown-linux-musl/release/act_rust   # -> statically linked

# 部署到 rootfs 并在 QEMU 运行
./scripts/deploy_to_rootfs.sh
./scripts/run_qemu.sh frame_000227.jpg frame_000000.jpg
```

> 大模型文件请用 `tools/export_fp32_onnx.py` 从 HF `bobodai/proj57_model` 复现。

## 仓库结构

```text
src/main.rs                           Rust 推理主程序
model/README.md                       模型导出说明与逐帧校验
tools/export_fp32_onnx.py             从 checkpoint 导出干净 fp32 ONNX
tools/fp32_to_fp16_weights.py         fp32 → fp16 权重瘦身
tools/host_ort_reference.py           host ONNX Runtime 对照脚本
scripts/deploy_to_rootfs.sh           debugfs 部署到 StarryOS rootfs
scripts/run_qemu.sh                   在 QEMU 上跑多帧判向
results/qemu_run_official_frames.txt  StarryOS/QEMU 实测日志
results/accuracy_eval.md              56 帧 tract vs 原 PyTorch 一致性评测
```
