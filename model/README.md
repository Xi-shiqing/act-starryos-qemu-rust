# 模型说明：导出 tract 用的 fp32 ONNX

本目录的 `act_clean_*.onnx` 由原始 PyTorch ACT 模型导出，供纯 Rust 的 `tract` 引擎使用。

## 来源与导出

原始模型：`bobodai/proj57_model/model.pt`（PyTorch checkpoint）。

用 `../tools/export_fp32_onnx.py` 按官方推理方式（`infer_cvae=True`，确定性）导出：

- 输入：`image[1,1,3,224,224]` + `state[1,2]`；CVAE latent 作为模型内部常量烘焙进图，**无需额外输入**。
- 输出：`action[1,8,3]`。
- 产物：`act_clean_fp32.onnx`（194 MB）。

再用 `../tools/fp32_to_fp16_weights.py` 把较大的权重（≥2048 元素）改存为 fp16 并插入 `Cast → fp32`，
**计算仍为 fp32**，仅减小文件体积：`act_clean_fp16w.onnx`（102 MB，部署用）。

## 校验

部署用的 fp16-weight 模型在 tract 中的输出与原始 PyTorch 模型逐帧一致。官方两帧（state=(0,0)）：

| 帧 | 期望 | tract diff | 判向 |
|---|---|---|---|
| frame_000000 | 左 | -0.00884 | 左 ✅ |
| frame_000227 | 右 | +0.00529 | 右 ✅ |

全部 56 帧明确转向上的逐帧一致性评测（tract 与原始 PyTorch 方向一致率 98.2%、相关系数 0.9965）
见 [`../results/accuracy_eval.md`](../results/accuracy_eval.md)。

## 复现

```bash
# 1. 下载原始 checkpoint
curl -L -o /tmp/model.pt https://huggingface.co/bobodai/proj57_model/resolve/main/model.pt
# 2. 导出 fp32 + 瘦身 fp16（需要 torch、torchvision、onnx）
python3 tools/export_fp32_onnx.py /tmp/model.pt model/act_clean_fp32.onnx
python3 tools/fp32_to_fp16_weights.py model/act_clean_fp32.onnx model/act_clean_fp16w.onnx
```
