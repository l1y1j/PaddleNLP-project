import os
import json
import argparse
import paddle
from paddle.distributed import fleet
from paddlenlp.transformers import AutoModelForCausalLM, AutoTokenizer
from paddlenlp.data import indexed_dataset, Stack
from paddle.io import DataLoader, DistributedBatchSampler
from paddlenlp.trainer import PreTrainingArguments, DataArguments, ModelArguments
from paddlenlp.trainer.trainer_utils import set_seed
import logging

logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default="./config/baichuan/postpretrain_argument.json", help="原始配置文件路径")
    parser.add_argument("--splits_dir", default="/home/linyujie/PaddleNLP/data/split_data", help="数据分片目录")
    parser.add_argument("--output_dir", default="/data/linyujie/PaddleNLP/checkpoints/pretrain_ckpts", help="Checkpoint输出目录")
    parser.add_argument("--num_splits", type=int, default=100, help="数据分片数")
    parser.add_argument("--start_step", type=int, default=0, help="起始step（用于resume）")
    parser.add_argument("--devices", default="4,5,6,7,8,9,10,11,12,13,14,15", help="GPU设备")
    return parser.parse_args()

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config

def create_data_args(config):
    data_args = DataArguments(
        input_dir=config["input_dir"],
        data_impl=config.get("data_impl", "mmap"),
        skip_warmup=config.get("skip_warmup", True),
        max_seq_length=config.get("max_seq_length", 1024),
        split=config.get("split", "949,50,1")
    )
    return data_args

def create_training_args(config, devices):
    training_args = PreTrainingArguments(
        per_device_train_batch_size=config.get("per_device_train_batch_size", 8),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 1),
        learning_rate=config.get("learning_rate", 1e-5),
        min_learning_rate=config.get("min_learning_rate", 1e-6),
        decay_steps=config.get("decay_steps", 1000),
        max_steps=1,  # 每个step跑一个优化步
        output_dir=config["output_dir"],
        do_train=True,
        do_eval=False,
        do_predict=False,
        seed=config.get("seed", 42),
        device=config.get("device", "iluvatar_gpu"),
        fp16=config.get("fp16", False),
        bf16=config.get("bf16", False),
        world_size=paddle.distributed.get_world_size(),
        local_rank=paddle.distributed.get_rank(),
        eval_iters=10,
        test_iters=100,
        dataloader_num_workers=config.get("dataloader_num_workers", 0)
    )
    return training_args

def create_model_args(config):
    model_args = ModelArguments(
        model_name_or_path=config["model_name_or_path"],
        tokenizer_name_or_path=config.get("tokenizer_name_or_path", config["model_name_or_path"]),
        continue_training=config.get("continue_training", False),
        use_fast_layer_norm=config.get("use_fast_layer_norm", False),
        hidden_dropout_prob=config.get("hidden_dropout_prob", 0.1),
        attention_probs_dropout_prob=config.get("attention_probs_dropout_prob", 0.1),
        fuse_attention_qkv=config.get("fuse_attention_qkv", None),
        fuse_attention_ffn=config.get("fuse_attention_ffn", None)
    )
    return model_args

def create_dataloader(dataset, training_args):
    train_sampler = DistributedBatchSampler(
        dataset,
        batch_size=training_args.per_device_train_batch_size,
        shuffle=True,
        num_replicas=training_args.world_size,
        rank=training_args.local_rank,
        drop_last=training_args.dataloader_drop_last
    )
    
    def _collate_data(data, stack_fn=Stack()):
        tokens_ = stack_fn([x["text"] for x in data])
        labels = tokens_[:, 1:]
        tokens = tokens_[:, :-1]
        return {"input_ids": tokens, "labels": labels}
    
    return DataLoader(
        dataset,
        batch_sampler=train_sampler,
        collate_fn=_collate_data,
        num_workers=training_args.dataloader_num_workers
    )

def main():
    args = parse_args()
    
    # 初始化分布式环境
    paddle.set_device(f"cuda:{args.devices.split(',')[0]}")  # 设置初始设备
    fleet.init(is_collective=True)
    
    # 加载配置文件
    config = load_config(args.config_path)
    
    # 创建参数对象
    model_args = create_model_args(config)
    data_args = create_data_args(config)
    training_args = create_training_args(config, args.devices)
    
    # 初始化模型和tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path)
    model.train()
    try:
        model.gradient_checkpointing_enable()
        logger.info("gradient_checkpointing enabled")
    except Exception:
        logger.info("gradient_checkpointing_enable not available")
    
    tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name_or_path)
    
    # 初始化优化器和学习率调度器
    warmup_steps = config.get("warmup_steps", int(config.get("warmup_ratio", 0.1) * 100))
    lr_scheduler = LinearAnnealingWithWarmupDecay(
        max_lr=training_args.learning_rate,
        min_lr=training_args.min_learning_rate,
        warmup_step=warmup_steps,
        decay_step=training_args.decay_steps,
        last_epoch=0
    )
    optimizer = paddle.optimizer.AdamW(
        learning_rate=lr_scheduler,
        parameters=model.parameters()
    )
    
    # 恢复checkpoint
    start_step = args.start_step
    if start_step > 0:
        checkpoint_dir = os.path.join(args.output_dir, f"step_{start_step-1:02d}")
        if os.path.exists(checkpoint_dir):
            model.set_state_dict(paddle.load(os.path.join(checkpoint_dir, "model.pdparams")))
            optimizer.set_state_dict(paddle.load(os.path.join(checkpoint_dir, "optimizer.pdopt")))
            logger.info(f"从 {checkpoint_dir} 恢复模型和优化器")
    
    # 设置种子
    set_seed(training_args.seed)
    
    # 训练循环
    os.makedirs(args.output_dir, exist_ok=True)
    total_batch_size = training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * training_args.world_size
    logger.info(f"***** 训练开始 *****")
    logger.info(f"  总步数 = {args.num_splits}")
    logger.info(f"  每设备batch大小 = {training_args.per_device_train_batch_size}")
    logger.info(f"  总batch大小 = {total_batch_size}")
    
    for step in range(start_step, args.num_splits):
        # 加载当前step数据
        data_prefix = os.path.join(args.splits_dir, f"data_{step:02d}")
        dataset = indexed_dataset.make_dataset(data_prefix, data_args.data_impl, skip_warmup=data_args.skip_warmup)
        if dataset is None:
            raise ValueError(f"加载失败: {data_prefix}.bin/idx")
        
        logger.info(f"Step {step}: 加载数据集 {data_prefix}，文档数: {len(dataset)}")
        
        # 构建DataLoader
        train_dataloader = create_dataloader(dataset, training_args)
        
        # 训练一个step
        accumulation_steps = 0
        total_loss = 0.0
        for batch in train_dataloader:
            outputs = model(**batch)
            loss = outputs.loss / training_args.gradient_accumulation_steps
            loss.backward()
            total_loss += loss.item()
            accumulation_steps += 1
            
            if accumulation_steps >= training_args.gradient_accumulation_steps:
                optimizer.step()
                optimizer.clear_grad()
                lr_scheduler.step()
                break  # 每step只跑gradient_accumulation_steps个batch
        
        logger.info(f"Step {step} 完成，平均损失: {total_loss / accumulation_steps:.4f}")
        
        # 保存checkpoint（仅rank 0）
        if training_args.local_rank == 0:
            checkpoint_dir = os.path.join(args.output_dir, f"step_{step:02d}")
            os.makedirs(checkpoint_dir, exist_ok=True)
            model.save_pretrained(checkpoint_dir)
            paddle.save(optimizer.state_dict(), os.path.join(checkpoint_dir, "optimizer.pdopt"))
            logger.info(f"Checkpoint 保存于 {checkpoint_dir}")
        
        # 释放资源
        del dataset, train_dataloader

    logger.info("训练完成")

if __name__ == "__main__":
    main()