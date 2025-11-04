# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import copy
import math
import os
import sys
import time
import shutil
from dataclasses import dataclass, field
from typing import Optional, Union, List
from paddle.distributed import fleet
import paddle
from paddle.io import DataLoader
import gc

from paddlenlp.data.causal_dataset import (
    build_train_valid_test_datasets,
    check_data_split,
    print_rank_0,
)
from paddlenlp.trainer import (
    PdArgumentParser,
    Trainer,
    TrainingArguments,
    get_last_checkpoint,
    set_seed,
    speed_metrics,
)
from paddlenlp.transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForCausalLMPipe,
    AutoTokenizer,
    CosineAnnealingWithWarmupDecay,
    LinearAnnealingWithWarmupDecay,
)
from paddlenlp.transformers.configuration_utils import LlmMetaConfig, llmmetaclass
from paddlenlp.utils.batch_sampler import DistributedBatchSampler
from paddlenlp.utils.log import logger
from paddlenlp.utils.tools import get_env_device
from paddlenlp.data import Stack

os.environ["USE_CASUAL_MASK"] = "True"

from paddlenlp.trainer.utils.doc import add_start_docstrings


@dataclass
@llmmetaclass
@add_start_docstrings(TrainingArguments.__doc__)
class PreTrainingArguments(TrainingArguments):
    min_learning_rate: float = field(
        default=1e-5,
        metadata={"help": "Minimum learning rate decayed to."},
    )
    decay_steps: float = field(
        default=None,
        metadata={
            "help": "The steps use to control the learning rate. If the step > decay_steps, will use the min_learning_rate."
        },
    )
    enable_linear_fused_grad_add: bool = field(
        default=False,
        metadata={
            "help": "Enable fused linear grad add strategy, which will reduce elementwise add for grad accumulation in the backward of nn.Linear."
        },
    )
    autotuner_benchmark: bool = field(
        default=False,
        metadata={"help": "Whether to run benchmark by autotuner. True for from_scratch and pad_max_length."},
    )
    unified_checkpoint: bool = field(
        default=True,
        metadata={"help": "Enable unified checkpoint strategy."},
    )
    splits_dir: str = field(
        default="/home/linyujie/PaddleNLP/data/split_data",
        metadata={"help": "Directory containing data splits (data_XX.bin/idx)."}
    )
    num_steps: int = field(
        default=100,
        metadata={"help": "Number of training steps, each using one data split."}
    )

    def __post_init__(self):
        super().__post_init__()
        from paddlenlp.trainer.trainer_utils import IntervalStrategy

        if self.autotuner_benchmark:
            self.max_steps = 5
            self.do_train = True
            self.do_export = False
            self.do_predict = False
            self.do_eval = False
            self.overwrite_output_dir = True
            self.load_best_model_at_end = False
            self.report_to = []
            self.save_strategy = IntervalStrategy.NO
            self.evaluation_strategy = IntervalStrategy.NO
            self.unified_checkpoint = False


@dataclass
class DataArguments:
    input_dir: str = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    split: str = field(default="949,50,1", metadata={"help": "Train/valid/test data split."})
    max_seq_length: int = field(
        default=1024,
        metadata={
            "help": "The maximum total input sequence length after tokenization. Sequences longer "
            "than this will be truncated, sequences shorter will be padded."
        },
    )
    share_folder: bool = field(
        default=False,
        metadata={"help": "Use share folder for data dir and output dir on multi machine."},
    )
    data_impl: str = field(default="mmap", metadata={"help": "The format of the preprocessed data."})
    skip_warmup: bool = field(
        default=True,
        metadata={"help": "Whether to skip the warmup process of mmap files."},
    )
    data_cache: str = field(default=None, metadata={"help": "The path of the cached dataset."})


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default="__internal_testing__/tiny-random-llama",
        metadata={
            "help": "Path to pretrained model or model identifier from https://paddlenlp.readthedocs.io/zh/latest/model_zoo/transformers.html"
        },
    )
    tokenizer_name_or_path: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    use_fast_layer_norm: bool = field(
        default=False,
        metadata={"help": "GPT3 model, use fast layernorm"},
    )
    hidden_dropout_prob: float = field(default=0.1, metadata={"help": "The hidden dropout prob."})
    attention_probs_dropout_prob: float = field(default=0.1, metadata={"help": "The attention hidden dropout prob."})
    fuse_attention_qkv: bool = field(
        default=None,
        metadata={"help": "whether to fuse attention qkv"},
    )
    fuse_attention_ffn: bool = field(
        default=None,
        metadata={"help": "whether to fuse first up and gate proj in mlp block"},
    )
    continue_training: bool = field(
        default=False,
        metadata={
            "help": "Pre-training from existing paddlenlp model weights. Default False and model will train from scratch."
        },
    )
    num_hidden_layers: Optional[int] = field(
        default=None,
        metadata={"help": "num_hidden_layers."},
    )

def create_pretrained_dataset(
    data_args,
    training_args,
    data_file,
    tokenizer,
    need_data=True,
):
    check_data_split(data_args.split, training_args.do_train, training_args.do_eval, training_args.do_predict)

    train_val_test_num_samples = [
        training_args.per_device_train_batch_size
        * training_args.dataset_world_size
        * training_args.max_steps
        * training_args.gradient_accumulation_steps,
        training_args.per_device_eval_batch_size
        * training_args.dataset_world_size
        * training_args.eval_iters
        * (training_args.max_steps // training_args.eval_steps + 1),
        training_args.per_device_eval_batch_size * training_args.dataset_world_size * training_args.test_iters,
    ]

    print_rank_0(" > datasets target sizes (minimum size):")
    if training_args.do_train:
        print_rank_0("    train:      {}".format(train_val_test_num_samples[0]))
    if training_args.do_eval:
        print_rank_0("    validation: {}".format(train_val_test_num_samples[1]))
    if training_args.do_predict:
        print_rank_0("    test:       {}".format(train_val_test_num_samples[2]))

    train_dataset, valid_dataset, test_dataset = build_train_valid_test_datasets(
        data_prefix=data_file,
        data_impl=data_args.data_impl,
        splits_string=data_args.split,
        train_val_test_num_samples=train_val_test_num_samples,
        seq_length=data_args.max_seq_length,
        seed=training_args.seed,
        skip_warmup=data_args.skip_warmup,
        share_folder=data_args.share_folder,
        data_cache_path=data_args.data_cache,
        need_data=need_data,
    )

    def _collate_data(data, stack_fn=Stack()):
        tokens_ = stack_fn([x["text"] for x in data])
        labels = copy.deepcopy(tokens_)[:, 1:]
        tokens = tokens_[:, :-1]
        return {
            "input_ids": tokens,
            "labels": labels,
        }

    # if need_data:
    #     if training_args.do_train and train_dataset is not None:
            # print_rank_0(f"Sample data for train mode.")
            # print_rank_0(tokenizer._decode(list(train_dataset[0]["text"])))
        # if training_args.do_eval and valid_dataset is not None:
        #     print_rank_0(f"Sample data for valid mode.")
        #     print_rank_0(tokenizer._decode(list(valid_dataset[0]["text"])))
        # if training_args.do_predict and test_dataset is not None:
        #     print_rank_0(f"Sample data for test mode.")
        #     print_rank_0(tokenizer._decode(list(test_dataset[0]["text"])))

    return train_dataset, valid_dataset, test_dataset, _collate_data


def get_train_data_file(args):
    # 修改：直接返回input_dir作为文件前缀，检查文件存在
    data_prefix = args.input_dir
    bin_file = f"{data_prefix}.bin"
    idx_file = f"{data_prefix}.idx"
    if not (os.path.isfile(bin_file) and os.path.isfile(idx_file)):
        raise FileNotFoundError(f"数据文件不存在: {bin_file} 或 {idx_file}")
    return [data_prefix]


class PretrainingTrainer(Trainer):
    def __init__(self, *args, data_args=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_pretraining = True
        self.data_args = data_args
        self.train_dataloader = None
        self.train_dataset = None

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        eval_dataloader = getattr(self, "eval_dataloader", None)
        if eval_dataloader is None:
            eval_dataset = self.eval_dataset if eval_dataset is None else eval_dataset
            eval_dataloader = self.get_eval_dataloader(eval_dataset)
            self.eval_dataloader = eval_dataloader

        start_time = time.time()
        compute_metrics = self.compute_metrics
        eval_loop = self.evaluation_loop

        output = eval_loop(
            eval_dataloader,
            description="Evaluation",
            prediction_loss_only=True if compute_metrics is None else None,
            ignore_keys=ignore_keys,
            max_eval_iters=self.args.eval_iters,
        )

        total_batch_size = self.args.eval_batch_size * self.args.world_size
        output.metrics.update(
            speed_metrics(
                metric_key_prefix,
                start_time,
                num_samples=output.num_samples,
                num_steps=math.ceil(output.num_samples / total_batch_size),
            )
        )

        self.log(output.metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, output.metrics)
        return output.metrics

    def _get_eval_sampler(self, eval_dataset) -> Optional[paddle.io.Sampler]:
        return DistributedBatchSampler(
            eval_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            shuffle=False,
            num_replicas=self.args.dataset_world_size,
            rank=self.args.dataset_rank,
            drop_last=self.args.dataloader_drop_last,
        )

    def _get_train_sampler(self, train_dataset) -> Optional[paddle.io.Sampler]:
        return DistributedBatchSampler(
            train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=False,
            num_replicas=self.args.dataset_world_size,
            rank=self.args.dataset_rank,
            drop_last=self.args.dataloader_drop_last,
        )
 
    def train(
        self,
        resume_from_checkpoint: Optional[Union[str, bool]] = None,
        ignore_keys_for_eval: Optional[List[str]] = None,
    ):
        args = self.args
        self.is_in_train = True

        # 初始化优化器
        optimizer = paddle.optimizer.AdamW(
            learning_rate=self.lr_scheduler,
            parameters=self.model.parameters()
        )
        self.optimizers = (optimizer, self.lr_scheduler)

        # resume 逻辑
        start_step = 0
        if resume_from_checkpoint:
            if 'step_' in str(resume_from_checkpoint):
                try:
                    start_step = int(str(resume_from_checkpoint).split('step_')[-1]) + 1
                except ValueError:
                    start_step = 0
            if os.path.exists(resume_from_checkpoint):
                model_path = os.path.join(resume_from_checkpoint, "model.pdparams")
                opt_path = os.path.join(resume_from_checkpoint, "optimizer.pdopt")
                if os.path.exists(model_path):
                    self.model.set_state_dict(paddle.load(model_path))
                if os.path.exists(opt_path):
                    optimizer.set_state_dict(paddle.load(opt_path))
                self.lr_scheduler.step(start_step)  # 恢复学习率到对应步数
                logger.info(f"从 {resume_from_checkpoint} 恢复模型和优化器 (起始 step = {start_step})")
            else:
                logger.warning(f"Checkpoint {resume_from_checkpoint} 不存在，忽略 resume")

        # 训练循环
        total_steps = args.num_steps
        total_batch_size = (
            args.per_device_train_batch_size *
            args.gradient_accumulation_steps *
            args.world_size
        )
        logger.info(f"***** 训练开始 *****")
        logger.info(f"  总步数 = {total_steps}")
        logger.info(f"  起始步 = {start_step}")
        logger.info(f"  每设备 batch 大小 = {args.per_device_train_batch_size}")
        logger.info(f"  总 batch 大小 = {total_batch_size}")

        for step in range(start_step, total_steps):
            # 1. 加载当前 step 的数据
            data_args = self.data_args
            # 拼接当前分片路径
            shard_path = os.path.join(args.splits_dir, f"data_{step:02d}", "data")
    
            # 注意：权重在前，路径在后
            data_prefix = [str(1.0), shard_path]

            self.train_dataset, _, _, data_collator = create_pretrained_dataset(
                data_args=data_args,
                training_args=args,
                data_file=data_prefix,
                tokenizer=self.tokenizer,
                need_data=True
            )

            if self.train_dataset is None or len(self.train_dataset) == 0:
                logger.error(f"数据集为空: {data_args.input_dir}")
                break

            # 2. 构建 DataLoader
            self.train_dataloader = DataLoader(
                self.train_dataset,
                batch_sampler=self._get_train_sampler(self.train_dataset),
                collate_fn=data_collator,
                # 这里因为为多进程Dataloader，在不断新建的过程中，旧进程可能会卡住不退出，导致内存泄漏。
                # 在每次创建新的dataloader的时候，如果旧的dataloader里面的worker进程没有释放，就会残留内存。
                # num_workers=args.dataloader_num_workers
                num_workers=0
            )

            # 3. 训练一个 step
            total_loss = 0.0
            accumulation_steps = 0
            for batch in self.train_dataloader:
                outputs = self.model(**batch)
                # loss = outputs.loss / args.gradient_accumulation_steps
                if isinstance(outputs, tuple):
                    loss = outputs[0] / args.gradient_accumulation_steps
                else:
                    loss = outputs.loss / args.gradient_accumulation_steps
                loss.backward()
                total_loss += loss.item()
                accumulation_steps += 1

                if accumulation_steps >= args.gradient_accumulation_steps:
                    optimizer.step()
                    optimizer.clear_grad()
                    self.lr_scheduler.step()
                    break  # 一个 step 只跑一个优化步

            avg_loss = total_loss / max(1, accumulation_steps)
            logger.info(f"Step {step} 完成，平均损失: {avg_loss:.4f}")

            # # 4. 保存 checkpoint（仅 rank0）
            checkpoint_dir = os.path.join(args.output_dir, f"step_{step:02d}")
            os.makedirs(checkpoint_dir, exist_ok=True) 
            self.model.save_pretrained(checkpoint_dir) 
            if paddle.distributed.get_rank() == 0: 
                paddle.save(optimizer.state_dict(), 
                os.path.join(checkpoint_dir, "optimizer.pdopt")) 
                # 保存 tokenizer 
                self.tokenizer.save_pretrained(checkpoint_dir) 
                # 保存训练参数 
                paddle.save(args, os.path.join(checkpoint_dir, "training_args.bin")) 
                logger.info(f"完整 Checkpoint 保存于 {checkpoint_dir}")

            # 5. 释放资源
            del self.train_dataset
            del self.train_dataloader
            gc.collect()
            paddle.device.cuda.empty_cache()

        return self.state


def main():
    parser = PdArgumentParser((ModelArguments, DataArguments, PreTrainingArguments))
    if len(sys.argv) >= 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file_and_cmd_lines()
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    paddle.distributed.init_parallel_env()
    strategy = fleet.DistributedStrategy()
    fleet.init(is_collective=True, strategy=strategy)
    if training_args.no_recompute_layers is not None:
        training_args.no_recompute_layers.sort()

    if training_args.enable_linear_fused_grad_add:
        from utils.fused_layers import mock_layers
        mock_layers()

    if model_args.tokenizer_name_or_path is None:
        model_args.tokenizer_name_or_path = model_args.model_name_or_path

    if data_args.data_cache is not None:
        os.makedirs(data_args.data_cache, exist_ok=True)

    training_args.device = "iluvatar_gpu"
    paddle.set_device(training_args.device)
    set_seed(seed=training_args.seed)

    training_args.eval_iters = 2
    training_args.test_iters = training_args.eval_iters * 10

    training_args.print_config(model_args, "Model")
    training_args.print_config(data_args, "Data")

    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, world_size: {training_args.world_size}, "
        + f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16 or training_args.bf16}"
    )

    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )

    tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name_or_path)
    config = AutoConfig.from_pretrained(model_args.model_name_or_path)
    LlmMetaConfig.set_llm_config(config, training_args)
    config.use_fast_layer_norm = model_args.use_fast_layer_norm

    config.seq_length = data_args.max_seq_length
    if not model_args.continue_training:
        config.max_position_embeddings = max(config.max_position_embeddings, data_args.max_seq_length)
        config.vocab_size = max(config.vocab_size, ((tokenizer.vocab_size - 1) // 128 + 1) * 128)
        logger.info(f"Reset vocab size to {config.vocab_size} for better amp performance.")

    config.num_hidden_layers = (
        model_args.num_hidden_layers if model_args.num_hidden_layers is not None else config.num_hidden_layers
    )
    if hasattr(config, "use_dualpipev"):
        config.use_dualpipev = "use_dualpipev" in training_args.pipeline_parallel_config
    if hasattr(config, "hidden_dropout_prob"):
        config.hidden_dropout_prob = model_args.hidden_dropout_prob
    if hasattr(config, "attention_probs_dropout_prob"):
        config.attention_probs_dropout_prob = model_args.attention_probs_dropout_prob
    if model_args.fuse_attention_qkv is not None:
        config.fuse_attention_qkv = model_args.fuse_attention_qkv
    if model_args.fuse_attention_ffn is not None:
        config.fuse_attention_ffn = model_args.fuse_attention_ffn

    if config.sequence_parallel:
        assert config.tensor_parallel_degree > 1, "tensor_parallel_degree must be larger than 1 for sequence parallel."
    assert (
        config.num_attention_heads % config.sep_parallel_degree == 0
    ), f"num_attention_heads:{config.num_attention_heads} must be divisible by sep_parallel_degree {config.sep_parallel_degree}"
    assert (
        config.seq_length % config.context_parallel_degree == 0
    ), f"seq_length:{config.seq_length} must be divisible by context_parallel_degree {config.context_parallel_degree}"

    if training_args.sharding_parallel_config is not None:
        if (
            "enable_stage1_allgather_overlap" in training_args.sharding_parallel_config
            or "enable_stage1_broadcast_overlap" in training_args.sharding_parallel_config
        ):
            from paddle.io.reader import use_pinned_memory
            use_pinned_memory(False)

    if get_env_device() == "xpu" and training_args.gradient_accumulation_steps > 1:
        try:
            from paddle_xpu.layers.nn.linear import LinearConfig
            LinearConfig.enable_accumulate_steps_opt()
            LinearConfig.set_accumulate_steps(training_args.gradient_accumulation_steps)
        except ImportError:
            pass

    print("Final pre-training config:", config)

    dtype = "float32"
    if training_args.fp16_opt_level == "O2":
        if training_args.fp16:
            dtype = "float16"
        if training_args.bf16:
            dtype = "bfloat16"

    model_class = AutoModelForCausalLM
    if training_args.pipeline_parallel_degree > 1:
        model_class = AutoModelForCausalLMPipe
        if "LLama" in str(config.architectures):
            try:
                from utils.register_reshard import register_pp_reshard_information
                register_pp_reshard_information(config.num_hidden_layers)
            except ImportError:
                print("Not register llama pp reshard information.")

    architectures_to_check = {"Qwen2Moe", "DeepseekV2", "DeepseekV3"}
    if (
        any(architecture in str(config.architectures) for architecture in architectures_to_check)
        and training_args.data_parallel_degree > 1
    ):
        training_args.use_expert_parallel = True

    if model_args.continue_training:
        if training_args.autotuner_benchmark:
            model = model_class.from_config(config, dtype=dtype)
        else:
            model = model_class.from_pretrained(
                model_args.model_name_or_path,
                config=config,
                dtype=dtype,
            )
    else:
        model = model_class.from_config(config, dtype=dtype)

    try:
        model.gradient_checkpointing_enable()
        print("gradient_checkpointing enabled")
    except Exception:
        print("gradient_checkpointing_enable not available for this model")

    if training_args.recompute:
        model.recompute_enable()

    if training_args.decay_steps is None:
        training_args.decay_steps = training_args.num_steps

    warmup_steps = training_args.warmup_steps if training_args.warmup_steps > 0 else training_args.warmup_ratio * training_args.num_steps

    lr_scheduler = None
    if training_args.lr_scheduler_type.value == "cosine":
        lr_scheduler = CosineAnnealingWithWarmupDecay(
            max_lr=training_args.learning_rate,
            min_lr=training_args.min_learning_rate,
            warmup_step=warmup_steps,
            decay_step=training_args.decay_steps,
            last_epoch=0,
        )
    elif training_args.lr_scheduler_type.value == "linear":
        lr_scheduler = LinearAnnealingWithWarmupDecay(
            max_lr=training_args.learning_rate,
            min_lr=training_args.min_learning_rate,
            warmup_step=warmup_steps,
            decay_step=training_args.decay_steps,
            last_epoch=0,
        )

    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint

    trainer = PretrainingTrainer(
        model=model,
        args=training_args,
        data_collator=None,
        train_dataset=None,
        eval_dataset=None,
        optimizers=(None, lr_scheduler),
        tokenizer=tokenizer,
        data_args=data_args,
    )

    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        if not training_args.autotuner_benchmark:
            metrics = train_result.metrics if hasattr(train_result, 'metrics') else {}
            if not int(os.getenv("test_ci_no_save_model", 0)):
                trainer.save_model()
            trainer.log_metrics("train", metrics)
            trainer.save_metrics("train", metrics)
            trainer.save_state()


if __name__ == "__main__":
    main()