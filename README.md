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

### 复现命令

本节给出两个可复现实验：

1. **官方原模型**：用 Python + ONNX Runtime 跑完整 666 帧，并展示 CSV 结果。
2. **QEMU + StarryOS**：启动 QEMU，在 StarryOS shell 里面跑 `act_static`，展示 StarryOS/QEMU 的输出。

### 1. 官方原模型 666 帧结果

在宿主机终端执行：

```bash
cd /root/OScompetition/task2_rknn
python3 tools/run_666_原模型_fp32.py
wc -l results/666帧_原模型_fp32.csv
tail -n 8 results/666帧_原模型_fp32.csv
ls -lh results/666帧_原模型_fp32.csv results/gif/666帧_原模型_fp32_*.gif
```

应该看到：

```text
667 results/666帧_原模型_fp32.csv
```

`667` 表示 1 行表头 + 666 帧推理结果。需要核对的输出包括：

- `python3 tools/run_666_原模型_fp32.py` 成功结束并打印 666 帧统计；
- `wc -l` 是 `667`；
- `tail` 能看到最后几帧 CSV 输出；
- `results/666帧_原模型_fp32.csv` 和 `results/gif/666帧_原模型_fp32_*.gif` 已生成。

### 2. QEMU + StarryOS 666 帧输出

先把完整 666 帧、manifest 和 ONNX 模型写进 QEMU 使用的 `disk.img`：

```bash
cd /root/OScompetition/task2_rknn
bash scripts/prepare_qemu_666_disk.sh
```

然后启动 QEMU。若已有 QEMU 正在使用 `disk.img`，需先在对应 QEMU 窗口按 `Ctrl+A`，再按 `X` 退出。

```bash
cd /root/OScompetition/repos/StarryOS/make
qemu-system-riscv64 \
  -m 1G -smp 1 -machine virt -bios default \
  -kernel ../StarryOS_riscv64-qemu-virt.bin \
  -device virtio-blk-pci,drive=disk0 \
  -drive id=disk0,if=none,format=raw,file=disk.img \
  -nographic -monitor none
```

进入 `starry:~#` 后，在 StarryOS shell 内执行完整 666 帧评测。这里使用静态链接的 `bin/act_static`；动态链接的 `bin/act_ort_infer` 不作为该实验的运行入口。

```sh
cd /root/proj57-act
bin/act_static \
  --model models/balancedcalib_static_qdq_conv_matmul_keep_action_head_fp16.onnx \
  --params config/act_params.json \
  --eval-manifest data/eval_manifest.csv \
  --dataset-root data/dataset \
  --threads 1 \
  --eval-turn-eps 0.005 \
  --eval-progress 1
```

需要核对的输出包括：

- 输出里出现 `eval_progress: 1/666`、`eval_progress: 2/666` 等进度；
- 运行结束后出现 `dataset_eval:` 汇总。

可选：先在 `starry:~#` 中执行单帧启动检查，确认静态二进制、模型和参数文件可正常加载：

```sh
cd /root/proj57-act
bin/act_static \
  --model models/balancedcalib_static_qdq_conv_matmul_keep_action_head_fp16.onnx \
  --image data/dataset/videos/observation.images.fpv/chunk-000/frame_000000.jpg \
  --params config/act_params.json \
  --state 0 0 \
  --threads 1 \
  --warmup 0 \
  --runs 1 \
  --deadband 0.005
```

如果要退出 QEMU：按 `Ctrl+A`，再按 `X`。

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
