#!/usr/bin/env python3
# 从原始 PyTorch checkpoint 导出干净的 fp32 ONNX（infer_cvae=True，确定性）。
# 与官方 infer.ipynb 的调用方式一致：model(image, state, action_target=None, infer_cvae=True)["action"]
# 输入 image[1,1,3,224,224] + state[1,2]，输出 action[1,8,3]。latent 统计为模型内部 buffer，已烘焙进图。
import sys, torch
from pathlib import Path

PROJ = Path("/root/OScompetition/repos/proj57")
sys.path.insert(0, str(PROJ))
from act.configuration_act import ACTConfig
from act.modeling_act import ACTModel

CKPT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/model.pt")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/root/OScompetition/act-rust/model/act_clean_fp32.onnx")


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, image, state):
        return self.m(image, state, action_target=None, infer_cvae=True)["action"]


def main():
    ckpt = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"]
    config_dict = ckpt.get("config", {})
    cfg = ACTConfig(**config_dict)
    model = ACTModel(cfg)
    model.load_state_dict(state_dict)
    model.eval()
    print("loaded; state_dim=%s latent_dim=%s chunk=%s action_dim=%s"
          % (config_dict.get("state_dim"), config_dict.get("latent_dim"),
             config_dict.get("action_chunk_size"), config_dict.get("action_dim")))

    wrap = Wrap(model).eval()
    dummy_image = torch.zeros(1, 1, 3, 224, 224)
    dummy_state = torch.zeros(1, config_dict.get("state_dim", 2))
    with torch.no_grad():
        out = wrap(dummy_image, dummy_state)
    print("dummy output shape:", tuple(out.shape))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrap, (dummy_image, dummy_state), str(OUT),
        input_names=["image", "state"], output_names=["action"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print("exported fp32 ONNX ->", OUT)


if __name__ == "__main__":
    main()
