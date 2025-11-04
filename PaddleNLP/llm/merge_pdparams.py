
# merge_4_pdparams.py
import os
import paddle
import numpy as np
from collections import defaultdict

paddle.set_device('cpu')  # 确保在 CPU 上

def extract_state_dict(obj):
    """提取 state_dict：适配多种 pdparams 存储结构"""
    if isinstance(obj, dict):
        for k in ('model', 'state_dict', 'model_state'):
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        return obj
    raise RuntimeError("不支持的 pdparams 格式")

def find_concat_axis(parts_shapes):
    # 寻找可以 concat 的轴（其他维度必须一致）
    nd = len(parts_shapes[0])
    for axis in range(nd):
        ok = True
        ref = parts_shapes[0]
        for s in parts_shapes[1:]:
            if any(s[i] != ref[i] for i in range(len(s)) if i != axis):
                ok = False
                break
        if ok:
            return axis
    return None

def merge_pdparams(dirpath, out_name="merged_model.pdparams"):
    # 找到分片文件并按 00-03 排序，排除 scheduler.pdparams
    files = sorted([
        os.path.join(dirpath,f) 
        for f in os.listdir(dirpath)
        if f.endswith(".pdparams") and "scheduler" not in f
    ])
    if not files:
        raise SystemExit("未找到模型 pdparams 分片文件（排除 scheduler）。")
    print("找到以下分片文件:", files)

    parts_map = defaultdict(list)  # name -> list of arrays
    for idx, f in enumerate(files):
        print("加载:", f)
        obj = paddle.load(f)
        sd = extract_state_dict(obj)
        for name, tensor in sd.items():
            if isinstance(tensor, paddle.Tensor):
                arr = tensor.numpy()
            else:
                arr = np.array(tensor)
            parts_map[name].append((idx, arr))

    merged = {}
    for name, parts in parts_map.items():
        parts = [p[1] for p in sorted(parts, key=lambda x: x[0])]
        if len(parts) == 1:
            merged[name] = paddle.to_tensor(parts[0])
        else:
            shapes = [p.shape for p in parts]
            axis = find_concat_axis(shapes)
            if axis is None:
                raise RuntimeError(f"无法自动确定拼接维度，参数 {name} 的分片 shapes={shapes}")
            merged_np = np.concatenate(parts, axis=axis)
            merged[name] = paddle.to_tensor(merged_np)

    outpath = os.path.join(dirpath, out_name)
    paddle.save(merged, outpath)
    print("合并完成，保存到：", outpath)

if __name__ == "__main__":
    import sys
    dirpath = sys.argv[1] if len(sys.argv)>1 else "."
    merge_pdparams(dirpath)

