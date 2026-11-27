"""Score the base model or a LoRA adapter using the same prompts and decoding."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from prepare_data import MMLU_REVISION, MMLU_TASKS, SYSTEM, format_question

MODEL = "swiss-ai/Apertus-8B-Instruct-2509"
REVISION = "cdb3e4f4ad41e0cc394bb92c302ac2eed57e9586"


def answer_letter(text):
    matches = re.findall(r"\bAnswer\s*:\s*([A-D])\b", text, re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    match = re.search(r"(?:^|\s)([A-D])[.!]?\s*$", text, re.IGNORECASE)
    return match.group(1).upper() if match else None


def load_examples(args):
    if args.benchmark == "medmcqa":
        with args.data.open(encoding="utf-8") as source:
            return [("medmcqa", row["prompt"], row["ground_truth"]) for row in map(json.loads, source)]
    from datasets import load_dataset

    examples = []
    for subject in MMLU_TASKS:
        dataset = load_dataset("cais/mmlu", subject, revision=MMLU_REVISION, split="test")
        for row in dataset.select(range(min(100, len(dataset)))):
            examples.append((subject, format_question(row["question"], row["choices"]), "ABCD"[row["answer"]]))
    return examples


def score(args, examples):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=REVISION, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=REVISION, device_map="auto", dtype=torch.bfloat16)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    counts = {}
    for start in range(0, len(examples), args.batch_size):
        batch = examples[start:start + args.batch_size]
        prompts = []
        for _, prompt, _ in batch:
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                                    pad_token_id=tokenizer.pad_token_id)
        responses = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for (subject, _, truth), response in zip(batch, responses):
            count = counts.setdefault(subject, Counter(total=0, correct=0, unparsed=0))
            answer = answer_letter(response)
            count["total"] += 1
            count["correct"] += int(answer == truth)
            count["unparsed"] += int(answer is None)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="Model ID or local base-model snapshot")
    parser.add_argument("--adapter", type=Path, help="Local adapter directory (omit for the base model)")
    parser.add_argument("--benchmark", choices=["medmcqa", "mmlu"], default="medmcqa")
    parser.add_argument("--data", type=Path, default=Path("json_datasets/my_test.jsonl"))
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("Batch size and token limit must be positive.")
    examples = load_examples(args)
    if not examples:
        parser.error("The evaluation set is empty.")
    counts = score(args, examples)
    total = sum(count["total"] for count in counts.values())
    correct = sum(count["correct"] for count in counts.values())
    report = {
        "model": args.model, "revision": REVISION, "adapter": str(args.adapter) if args.adapter else None,
        "benchmark": args.benchmark, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
        "correct": correct, "total": total, "accuracy": correct / total, "by_subject": counts,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{correct}/{total} correct ({correct/total:.2%}) | {args.output}")


if __name__ == "__main__":
    main()
