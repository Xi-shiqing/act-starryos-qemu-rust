import onnx, numpy as np, sys
from onnx import numpy_helper, helper, TensorProto

# 把较大的 fp32 权重(≥2048 元素)改存为 fp16 并插 Cast→fp32，计算仍 fp32，文件约减半。
SRC = sys.argv[1] if len(sys.argv) > 1 else "act-rust/model/act_clean_fp32.onnx"
DST = sys.argv[2] if len(sys.argv) > 2 else "act-rust/model/act_clean_fp16w.onnx"
m=onnx.load(SRC); g=m.graph

# consumers map
init={i.name:i for i in g.initializer}
THRESH=2048  # only cast large weight tensors; keep small params fp32
big=[]
for name,t in list(init.items()):
    if t.data_type==TensorProto.FLOAT:
        arr=numpy_helper.to_array(t)
        if arr.size>=THRESH:
            big.append(name)

big=set(big)
# replace each big float initializer with fp16 initializer (name+"_f16") + Cast node -> original name
new_inits=[]
cast_nodes=[]
keep_inits=[]
for t in g.initializer:
    if t.name in big:
        arr=numpy_helper.to_array(t).astype(np.float16)
        f16=numpy_helper.from_array(arr, t.name+"_f16")
        new_inits.append(f16)
        cast_nodes.append(helper.make_node("Cast",[t.name+"_f16"],[t.name],
                          to=TensorProto.FLOAT, name="castf16_"+t.name))
    else:
        keep_inits.append(t)

del g.initializer[:]; g.initializer.extend(keep_inits+new_inits)
# prepend cast nodes (topo: casts produce original names used downstream; put them first)
nodes=cast_nodes+list(g.node)
del g.node[:]; g.node.extend(nodes)

m=onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m, full_check=False)
onnx.save(m, DST)
import os
print("fp16-weight model:",DST, "%.1f MB"%(os.path.getsize(DST)/1e6))
print("cast nodes added:",len(cast_nodes))
