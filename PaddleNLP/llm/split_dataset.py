# import numpy as np
# import os
# from paddlenlp.data import indexed_dataset
# import argparse

# def split_dataset(input_prefix, output_dir, data_impl='mmap', num_splits=100, samples_per_split=1000):
#     # 加载原始数据集
#     dataset = indexed_dataset.make_dataset(input_prefix, data_impl, skip_warmup=True)
#     if dataset is None:
#         raise ValueError(f"无法从 '{input_prefix}' 加载数据集。请确保 .bin 和 .idx 文件存在，且前缀正确（无后缀或结尾斜杠）。")
    
#     total_samples = len(dataset)  # 文档数
#     print(f"总文档数: {total_samples}")
    
#     # 获取dtype的类型类（可调用）
#     if total_samples > 0:
#         token_dtype = dataset[0].dtype.type  # 修改这里：添加 .type 获取 np.uint16 等类
#     else:
#         token_dtype = np.uint16  # 默认使用uint16（基于您的输出）
#     print(f"Token 数据类型: {token_dtype}")

#     # 只取需要的样本
#     max_samples = min(total_samples, num_splits * samples_per_split)

#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir)

#     for i in range(num_splits):
#         start_sample = i * samples_per_split
#         end_sample = min(start_sample + samples_per_split, max_samples)
        
#         # 创建新builder for this split
#         split_name = f"{i:02d}"
#         output_prefix = os.path.join(output_dir, f"data_{split_name}")
#         builder = indexed_dataset.make_builder(output_prefix + ".bin", data_impl, token_dtype)  # 使用类型类
        
#         # 添加样本
#         for j in range(start_sample, end_sample):
#             doc = dataset[j]  # tokens 的 numpy 数组
#             builder.add_item(doc)
#             builder.end_document()
        
#         # 保存
#         builder.finalize(output_prefix + ".idx")
#         print(f"保存分片 {split_name}，包含 {end_sample - start_sample} 个样本")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input_prefix", default="/home/linyujie/PaddleNLP/data/data/pre_data", help="输入 bin/idx 前缀（无后缀）")
#     parser.add_argument("--output_dir", default="/home/linyujie/PaddleNLP/data/splits", help="输出目录")
#     parser.add_argument("--data_impl", default="mmap", help="数据实现方式: mmap 或 lazy")
#     parser.add_argument("--num_splits", type=int, default=100)
#     parser.add_argument("--samples_per_split", type=int, default=1000)
#     args = parser.parse_args()
    
#     split_dataset(args.input_prefix, args.output_dir, args.data_impl, args.num_splits, args.samples_per_split)
import numpy as np
import os
from paddlenlp.data import indexed_dataset
import argparse

def split_dataset(input_prefix, output_dir, data_impl='mmap', num_splits=100, samples_per_split=1000):
    # 加载原始数据集
    dataset = indexed_dataset.make_dataset(input_prefix, data_impl, skip_warmup=True)
    if dataset is None:
        raise ValueError(f"无法从 '{input_prefix}' 加载数据集。请确保 .bin 和 .idx 文件存在，且前缀正确（无后缀或结尾斜杠）。")
    
    total_samples = len(dataset)  # 文档数
    print(f"总文档数: {total_samples}")
    
    # 获取dtype的类型类（可调用）
    if total_samples > 0:
        token_dtype = dataset[0].dtype.type  # 修改这里：添加 .type 获取 np.uint16 等类
    else:
        token_dtype = np.uint16  # 默认使用uint16（基于您的输出）
    print(f"Token 数据类型: {token_dtype}")

    # 只取需要的样本
    max_samples = min(total_samples, num_splits * samples_per_split)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for i in range(num_splits):
        start_sample = i * samples_per_split
        end_sample = min(start_sample + samples_per_split, max_samples)
        
        # 创建子目录 for this split
        split_name = f"data_{i:02d}"
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        output_prefix = os.path.join(split_dir, "data")  # 生成data_XX/data.bin和data.idx
        builder = indexed_dataset.make_builder(output_prefix + ".bin", data_impl, token_dtype)
        
        # 添加样本
        for j in range(start_sample, end_sample):
            doc = dataset[j]  # tokens 的 numpy 数组
            builder.add_item(doc)
            builder.end_document()
        
        # 保存
        builder.finalize(output_prefix + ".idx")
        print(f"保存分片 {split_name}，包含 {end_sample - start_sample} 个样本")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_prefix", default="/home/linyujie/PaddleNLP/data/data/pre_data", help="输入 bin/idx 前缀（无后缀）")
    parser.add_argument("--output_dir", default="/home/linyujie/PaddleNLP/data/split_data", help="输出目录")
    parser.add_argument("--data_impl", default="mmap", help="数据实现方式: mmap 或 lazy")
    parser.add_argument("--num_splits", type=int, default=100)
    parser.add_argument("--samples_per_split", type=int, default=4000)
    args = parser.parse_args()
    
    split_dataset(args.input_prefix, args.output_dir, args.data_impl, args.num_splits, args.samples_per_split)