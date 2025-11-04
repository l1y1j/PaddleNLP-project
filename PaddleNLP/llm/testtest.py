from paddlenlp.data import indexed_dataset

input_prefix = "/home/linyujie/PaddleNLP/data/data/pre_data"  # 注意不要加后缀
dataset = indexed_dataset.make_dataset(input_prefix, "mmap", skip_warmup=True)

print("总样本数（文档数）:", len(dataset))
