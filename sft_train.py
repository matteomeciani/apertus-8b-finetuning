# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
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

# Modified for the ETH project and its portable training workflow.

import os
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from trl import ModelConfig, ScriptArguments, SFTConfig, SFTTrainer, TrlParser, get_peft_config


def convert_to_messages(example):
    messages = []
    if example.get("instruction"):
        messages.append({"role": "system", "content": example["instruction"]})
    messages.extend([
        {"role": "user", "content": example.get("input", "")},
        {"role": "assistant", "content": example.get("output", "")},
    ])
    return {"messages": messages}


def as_chat(dataset):
    if "messages" in dataset.column_names:
        return dataset
    return dataset.map(convert_to_messages, remove_columns=dataset.column_names)


def main():
    parser = TrlParser((ScriptArguments, SFTConfig, ModelConfig))
    script, training, model = parser.parse_args_and_config()
    source = Path(script.dataset_name)
    validation = None
    if source.suffix in {".json", ".jsonl"}:
        train = load_dataset("json", data_files=str(source), split="train")
        val_path = source.with_name(source.name.replace("train", "val"))
        if val_path != source and val_path.is_file() and training.eval_strategy != "no":
            validation = load_dataset("json", data_files=str(val_path), split="train")
    else:
        train = load_dataset(script.dataset_name, script.dataset_config, split=script.dataset_train_split)
    if training.eval_strategy != "no" and validation is None:
        split = train.train_test_split(test_size=0.1, seed=training.seed)
        train, validation = split["train"], split["test"]

    base = os.getenv("MODEL_PATH") or model.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(base, revision=model.model_revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    training.model_init_kwargs = {
        "revision": model.model_revision, "dtype": model.dtype,
        "attn_implementation": model.attn_implementation,
    }
    trainer = SFTTrainer(
        model=base, args=training, train_dataset=as_chat(train),
        eval_dataset=as_chat(validation) if validation is not None else None,
        processing_class=tokenizer, peft_config=get_peft_config(model),
    )
    trainer.train()
    trainer.save_model(training.output_dir)
    if training.push_to_hub:
        trainer.push_to_hub(dataset_name=script.dataset_name)


if __name__ == "__main__":
    main()
