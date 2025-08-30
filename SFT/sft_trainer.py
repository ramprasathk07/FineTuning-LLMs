import os
import re
import json
import time
import random
from types import SimpleNamespace
from typing import Optional, List, Dict, Any

import torch
import torch.distributed as dist
import pandas as pd
from datasets import Dataset, load_dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from trl import SFTTrainer
from peft import LoraConfig
import wandb

from metrics import create_compute_metrics_function

class SFT_Trainer:
    def __init__(self, args):
        self.args = args
        self._model = None
        self._tokenizer = None
        self.dataset = None
        self.trainer = None
        self.compute_metrics_fn = None

        # XML tags
        self.reasoning_start = "<think>"
        self.reasoning_end = "</think>"
        self.solution_start = "<answer>"
        self.solution_end = "</answer>"

        # A compact system directive we’ll prepend to every sample
        # self.system_directive_think = (
        #     "\\think You are an expert in logical reasoning. "
        #     f"Think step by step between {self.reasoning_start} and {self.reasoning_end}, "
        #     f"then give ONLY the final option between {self.solution_start} and {self.solution_end}."
        # )
        # self.system_directive_nothink = (
        #     "You are an expert in logical reasoning. "
        #     "Do NOT show your chain-of-thought; provide ONLY the final option "
        #     f"between {self.solution_start} and {self.solution_end}."
        # )

        self.system_directive_think = (
            # Use generic Qwen3 branding (optional), keep system prompt minimal
            "/think\n"
            "Answer the following question with detailed step-by-step reasoning.\n"
        )

        self.system_directive_nothink = (
            # Rely on Qwen3's default behavior and just request final answer
            "/no_think\n"
            "Provide only the final answer to the following question, without reasoning.\n"
        )

    # -------------------- Environment --------------------
    def _set_environment(self):
        os.environ["WANDB_PROJECT"] = getattr(self.args, "wandb_project", "sft-trainer")
        os.environ["WANDB_WATCH"] = "false"
        os.environ["WANDB_DISABLED"] = "false"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        if hasattr(self.args, "gpu_ids") and self.args.gpu_ids:
            gpu_ids = [int(x.strip()) for x in self.args.gpu_ids.split(",") if x.strip().isdigit()]
        else:
            gpu_ids = [0]

        if not gpu_ids:
            gpu_ids = [0]

        is_rocm = False
        if torch.cuda.is_available():
            try:
                name = torch.cuda.get_device_name(gpu_ids[0]).lower()
                if "amd" in name or "gfx" in name:
                    is_rocm = True
            except Exception:
                pass

        if is_rocm:
            os.environ["HIP_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))

        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("LOCAL_RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29500")

        os.environ.setdefault("TORCH_DISTRIBUTED_BACKEND", "gloo")
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")

        print(f"Detected platform: {'ROCm (AMD)' if is_rocm else 'CUDA (NVIDIA)'}")
        print(f"HIP_VISIBLE_DEVICES: {os.environ.get('HIP_VISIBLE_DEVICES')}")
        print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
        print(f"Requested GPU IDs: {gpu_ids}")
        print(f"PyTorch sees {torch.cuda.device_count()} CUDA devices")

        if not dist.is_initialized():
            try:
                backend = 'gloo'
                if torch.cuda.is_available():
                    # Prefer NCCL if present on NVIDIA; gloo elsewhere
                    if not is_rocm and dist.is_nccl_available():
                        backend = 'nccl'
                dist.init_process_group(
                    backend=backend,
                    init_method='env://',
                    rank=int(os.environ["RANK"]),
                    world_size=int(os.environ["WORLD_SIZE"])
                )
                print(f"Distributed initialized with backend: {backend}")
            except Exception as e:
                print(f"Warning: could not initialize distributed group: {e}")
                print("Proceeding without distributed training.")

        if torch.cuda.is_available() and gpu_ids:
            torch.cuda.set_device(gpu_ids[0])
            print(f"Set default device to index {gpu_ids[0]}")

        return gpu_ids

    # -------------------- Model / Tokenizer --------------------
    def _build_model_and_tokenizer(self):
        """
        Build model and tokenizer in a safe order:
        1) load model
        2) load tokenizer
        3) add special tokens
        4) resize model embeddings (exactly once)
        """
        # Metrics (depends on tokenizer name only)
        self.compute_metrics_fn = create_compute_metrics_function(
            tokenizer_name=self.args.model_name_or_path
        )

        # 1) model
        if self._model is None:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.args.model_name_or_path,
                trust_remote_code=self.args.trust_remote_code,
            )

            if torch.cuda.is_available():
                self._model = self._model.to("cuda")
            self._model.config.use_cache = False
            if hasattr(self._model.config, "pretraining_tp"):
                self._model.config.pretraining_tp = 1

        # 2) tokenizer
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.args.model_name_or_path,
                trust_remote_code=self.args.trust_remote_code,
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._tokenizer.padding_side = "right"
            self._tokenizer.model_max_length = self.args.max_seq_length

            # 3) special tokens
            special_tokens_dict = {
                "additional_special_tokens": [
                    self.reasoning_start, self.reasoning_end,
                    self.solution_start, self.solution_end
                ]
            }
            added = self._tokenizer.add_special_tokens(special_tokens_dict)
            if added:
                print(f"Added {added} special tokens.")

            # 4) resize model embeddings AFTER adding tokens
            self._model.resize_token_embeddings(len(self._tokenizer))
            print("Resized model embeddings to", len(self._tokenizer))

        return self._model, self._tokenizer

    @property
    def model(self):
        if self._model is None:
            self._build_model_and_tokenizer()
        return self._model

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._build_model_and_tokenizer()
        return self._tokenizer

    # -------------------- Data --------------------
    # def _load_dataset(self) -> List[Dict]:
    #     items = []

    #     if not self.args.is_huggingface_dataset and not os.path.exists(self.args.dataset_file):
    #         raise FileNotFoundError(f"Dataset file {self.args.dataset_file} not found.")

    #     if self.args.is_huggingface_dataset:
    #         streamed = load_dataset(self.args.dataset_file, split="train", streaming=True)
    #         if self.args.dataset_size == -1:
    #             raw_list = list(streamed)
    #         else:
    #             raw_list = list(
    #                 streamed.shuffle(buffer_size=self.args.dataset_size, seed=self.args.seed).take(self.args.dataset_size)
    #             )
    #     else:
    #         with open(self.args.dataset_file, "r") as f:
    #             full_data = json.load(f)
    #         raw_list = full_data if self.args.dataset_size == -1 else full_data[: self.args.dataset_size]

    #     required_keys = ["question", "think_response", "no_think_response", "golden_answer"]
    #     sample_data = raw_list[0] if raw_list else {}
    #     missing_keys = [k for k in required_keys if k not in sample_data]
    #     if missing_keys:
    #         raise ValueError(f"Dataset missing required keys: {missing_keys}")

    #     think_count = 0
    #     nothink_count = 0

    #     for sample in raw_list:
    #         mode = random.choice(["think", "nothink"])
    #         if mode == "think":
    #             think_count += 1
    #         else:
    #             nothink_count += 1

    #         items.append(
    #             {
    #                 "mode": mode,
    #                 "question": sample["question"],
    #                 "think_response": sample["think_response"],
    #                 "no_think_response": sample["no_think_response"],
    #                 "golden_answer": sample["golden_answer"],
    #             }
    #         )

    #     print(f"Dataset split: {think_count} think, {nothink_count} nothink")

    #     df = pd.DataFrame(items)
    #     out_path = getattr(self.args, "parquet_path", "dataset.parquet")
    #     df.to_parquet(out_path, index=False)
    #     print(f"Saved {len(items)} samples to {out_path}")

    #     return items

    def _load_dataset(self) -> List[Dict]:
        items = []

        if not self.args.is_huggingface_dataset and not os.path.exists(self.args.dataset_file):
            raise FileNotFoundError(f"Dataset file {self.args.dataset_file} not found.")

        if self.args.is_huggingface_dataset:
            streamed = load_dataset(self.args.dataset_file, split="train", streaming=True)
            if self.args.dataset_size == -1:
                raw_list = list(streamed)
            else:
                raw_list = list(
                    streamed.shuffle(buffer_size=self.args.dataset_size, seed=self.args.seed).take(self.args.dataset_size)
                )
        else:
            with open(self.args.dataset_file, "r") as f:
                full_data = json.load(f)
            raw_list = full_data if self.args.dataset_size == -1 else full_data[: self.args.dataset_size]

        required_keys = ["question", "think_response", "no_think_response", "golden_answer"]
        sample_data = raw_list[0] if raw_list else {}
        missing_keys = [k for k in required_keys if k not in sample_data]
        if missing_keys:
            raise ValueError(f"Dataset missing required keys: {missing_keys}")

        think_count = 0
        nothink_count = 0

        for sample in raw_list:
            # 75% think, 25% nothink
            mode = random.choices(["think", "nothink"], weights=[0.75, 0.25], k=1)[0]

            if mode == "think":
                think_count += 1
            else:
                nothink_count += 1

            items.append(
                {
                    "mode": mode,
                    "question": sample["question"],
                    "think_response": sample["think_response"],
                    "no_think_response": sample["no_think_response"],
                    "golden_answer": sample["golden_answer"],
                }
            )

        print(f"Dataset split: {think_count} think, {nothink_count} nothink")

        df = pd.DataFrame(items)
        out_path = getattr(self.args, "parquet_path", "dataset.parquet")
        df.to_parquet(out_path, index=False)
        print(f"Saved {len(items)} samples to {out_path}")
        return items

    def _format_dataset(self, raw_items: List[Dict]) -> Dataset:
        """
        Formats items into a chat-style prompt with XML tagging,
        using tokenizer.apply_chat_template when available.
        """

        formatted = []

        for idx, item in enumerate(raw_items):
            try:
                if item["mode"] == "think":
                    directive = self.system_directive_think
                    think_text = item["think_response"].strip()

                    # Extract reasoning vs solution
                    if "</think>" in think_text:
                        reasoning_part = think_text.split("</think>")[0].replace("<think>", "").strip()
                        solution_part = think_text.split("</think>")[-1].strip()
                    else:
                        # fallback if missing </think>
                        reasoning_part = think_text
                        solution_part = ""

                    assistant_response = (
                        f"{self.reasoning_start}\n"
                        f"{reasoning_part}\n"
                        f"{self.reasoning_end}\n\n"
                        f"{self.solution_start}\n"
                        f"{solution_part}\n"
                        f"{self.solution_end}"
                    )

                else:  # mode = nothink
                    directive = self.system_directive_nothink
                    assistant_response = (
                        f"{self.solution_start}\n"
                        f"{item['no_think_response'].strip()}\n"
                        f"{self.solution_end}"
                    )

                # Build message sequence
                messages = [
                    {"role": "system", "content": directive},
                    {"role": "user", "content": f"Question: {item['question'].strip()}"},
                    {"role": "assistant", "content": assistant_response},
                ]

                # Use chat template if supported
                if hasattr(self.tokenizer, "apply_chat_template"):
                    text = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=False
                    )
                else:
                    text = (
                        directive + "\n\n"
                        f"Human: Question: {item['question'].strip()}\n\n"
                        f"Assistant: {assistant_response}"
                    )

                formatted.append({
                    "text": text,
                    "mode": item["mode"],
                    "question": item["question"],
                    "response": assistant_response,
                    "golden_answer": item.get("golden_answer", ""),
                })

            except Exception as e:
                print(f"Error formatting sample {idx}: {e}")
                continue

        # Save first 20 entries into a txt file
        save_limit = min(20, len(formatted))
        with open("formatted_samples.txt", "w", encoding="utf-8") as f:
            for i in range(save_limit):
                f.write(f"### Sample {i+1}\n")
                f.write(formatted[i]["text"] + "\n\n")

        print(f"Saved {save_limit} samples to formatted_samples.txt")

        return Dataset.from_list(formatted)


    def load_dataset(self):
        print(f"Loading dataset from: {self.args.dataset_file}")
        raw_items = self._load_dataset()
        self.dataset = self._format_dataset(raw_items)
        print(f"Dataset loaded with {len(self.dataset)} items")

    # -------------------- LoRA --------------------
    # def setup_peft_config(self) -> LoraConfig:
    #     return LoraConfig(
    #         r=self.args.lora_r,
    #         lora_alpha=self.args.lora_alpha,
    #         lora_dropout=self.args.lora_dropout,
    #         bias="none",
    #         task_type="CAUSAL_LM",
    #         target_modules="all-linear",  # keep as you used; adjust if your base arch needs specific modules
    #     )

    def setup_peft_config(self) -> LoraConfig:
        return LoraConfig(
            r=self.args.lora_r,
            lora_alpha=self.args.lora_alpha,
            lora_dropout=self.args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",  # query projection
                "k_proj",  # key projection
                "v_proj",  # value projection
                "o_proj",  # output projection
                "gate_proj",  # feed-forward gating
                "up_proj",    # FFN expansion
                "down_proj",  # FFN reduction
            ],
        )

    # -------------------- WandB --------------------
    def setup_wandb(self):
        if not getattr(self.args, "disable_wandb", False):
            try:
                wandb.init(
                    project=self.args.wandb_project,
                    name=self.args.wandb_run_name,
                    config={
                        "model_name": self.args.model_name_or_path,
                        "learning_rate": self.args.learning_rate,
                        "num_train_epochs": self.args.num_train_epochs,
                        "per_device_train_batch_size": self.args.per_device_train_batch_size,
                        "gradient_accumulation_steps": self.args.gradient_accumulation_steps,
                        "lora_r": self.args.lora_r,
                        "lora_alpha": self.args.lora_alpha,
                        "lora_dropout": self.args.lora_dropout,
                        "max_seq_length": self.args.max_seq_length,
                        "dataset_file": self.args.dataset_file,
                        "gpu_ids": self.args.gpu_ids,
                    },
                )
                print("Weights & Biases initialized successfully")
            except Exception as e:
                print(f"WandB initialization failed: {e}. Continuing without WandB.")
                self.args.disable_wandb = True

    # -------------------- Train --------------------
    def formatting_prompts_func(self,example):
        return example["text"]  # or join multiple fields if needed


    def train_sft(self):
        print("Starting SFT training...")

        # Training args with visible loss/eval hooks
        training_args = TrainingArguments(
            output_dir=self.args.output_dir,
            num_train_epochs=self.args.num_train_epochs,
            per_device_train_batch_size=self.args.per_device_train_batch_size,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            learning_rate=float(self.args.learning_rate),
            weight_decay=0.01,
            fp16=False,
            bf16=True,
            max_grad_norm=0.3,
            max_steps=-1,
            warmup_ratio=0.03,
            group_by_length=True,
            lr_scheduler_type="cosine",
            save_strategy="steps",
            save_steps=200,
            save_total_limit=3,
            logging_steps=10,
            report_to="wandb" if not getattr(self.args, "disable_wandb", False) else "none",
            # formatting_func = self.formatting_prompts_func 
            # evaluation_strategy="no",  # set to "steps" with a val set if you have one
            # eval_steps=200,
        )

        peft_config = self.setup_peft_config()

        # Let TRL/SFTTrainer create the default optimizer (stable choice).
        self.trainer = SFTTrainer(
            model=self.model,
            processing_class=self.tokenizer,
            args=training_args,
            train_dataset=self.dataset,
            peft_config=peft_config,
            compute_metrics=self.compute_metrics_fn,
            # dataset_text_field="text",   
            formatting_func = self.formatting_prompts_func,
                       # <-- IMPORTANT: supervise on this field
            # max_seq_length=self.args.max_seq_length # <-- ensure consistent truncation
        )


        self.trainer.train()

        print(f"Saving LoRA adapters and tokenizer to {self.args.output_dir}")
        self.trainer.save_model(self.args.output_dir)
        self.tokenizer.save_pretrained(self.args.output_dir)

        print("SFT training completed successfully")

    def train(self):
        self.load_dataset()
        _ = self._set_environment()
        self.setup_wandb()
        self.train_sft()
        if not getattr(self.args, "disable_wandb", False) and wandb.run:
            wandb.finish()


if __name__ == "__main__":
    import yaml
    cfg_path = "/root/RAM/sft_config.yaml"
    with open(cfg_path, "r") as f:
        data = yaml.safe_load(f)

    args = SimpleNamespace(**data)
    trainer = SFT_Trainer(args)
    trainer.train()
