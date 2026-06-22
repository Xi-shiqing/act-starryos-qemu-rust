#!/usr/bin/env python3
# host 端用 ONNX Runtime 跑干净 fp32 模型，作为 tract 输出的对照（判向 = 轮速差符号）。
# 依赖: onnxruntime numpy pillow torchvision
#   默认 pip 镜像可能没有 onnxruntime，用 --index-url https://pypi.org/simple/
# 用法: python3 tools/host_ort_reference.py <frame.jpg> [model.onnx]
import sys, numpy as np, onnxruntime as ort
from PIL import Image
from torchvision import transforms  # 与官方 infer.ipynb 一致的预处理

frame = sys.argv[1] if len(sys.argv) > 1 else "frame_000227.jpg"
model = sys.argv[2] if len(sys.argv) > 2 else "model/act_clean_fp32.onnx"

# 归一化/反归一化参数（act_params.json / stats.json）
q01 = np.array([-0.079, 0.0], np.float32); q99 = np.array([0.2, 0.2], np.float32)
aq01 = np.array([-0.1, 0.0, 0.0], np.float32); aq99 = np.array([0.2, 0.2, 0.0], np.float32)

TF = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
img = TF(Image.open(frame).convert("RGB")).unsqueeze(0).unsqueeze(0).numpy().astype(np.float32)
state = (2 * (np.zeros(2, np.float32) - q01) / np.where(q99 - q01 == 0, 1e-8, q99 - q01) - 1)
state = state.astype(np.float32).reshape(1, 2)

s = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
feed = {i.name: (img if len(i.shape) == 5 else state) for i in s.get_inputs()}
a = s.run(None, feed)[0].reshape(-1)
left = (a[0] + 1) * 0.5 * (aq99[0] - aq01[0]) + aq01[0]
right = (a[1] + 1) * 0.5 * (aq99[1] - aq01[1]) + aq01[1]
diff = left - right
print(f"{frame}: left={left:+.6f} right={right:+.6f} diff={diff:+.6f} "
      f"-> {'right' if diff > 0 else 'left'}")
