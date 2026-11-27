"""Recreate the mixed training data and the MedMCQA evaluation set."""
import argparse
import json
import random
from pathlib import Path

MMLU_TASKS = (
    "clinical_knowledge", "professional_medicine", "anatomy",
    "medical_genetics", "college_medicine", "college_biology",
)
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
MEDMCQA_REVISION = "91c6572c454088bf71b679ad90aa8dffcd0d5868"
SYSTEM = "You are a medical expert. Analyze medical questions step-by-step and select the best option."


def format_question(question, choices):
    options = "\n".join(f"{letter}) {choice}" for letter, choice in zip("ABCD", choices))
    return (f"Question: {question}\n\nOptions:\n{options}\n\n"
            "Provide your step-by-step analysis, then state your answer as 'Answer: X' where X is the option letter.")


def format_example(example, source):
    if source == "medmcqa":
        if len(example["exp"] or "") < 100:
            return None
        choices = [example[key] for key in ("opa", "opb", "opc", "opd")]
        index = example["cop"]
    else:
        choices = example["choices"]
        index = example["answer"]
    if len(choices) != 4 or index not in range(4):
        return None

    answer = "ABCD"[index]
    prompt = format_question(example["question"], choices)
    response = f"Answer: {answer}"
    if source == "medmcqa":
        response = f"Analysis: {example['exp']}\n\n{response}"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    return {"messages": messages, "ground_truth": answer, "prompt": prompt, "source": source}


def split_examples(medical, mmlu):
    if len(medical) < 4500 or len(mmlu) < 1000:
        raise ValueError("The historical split needs 4,500 MedMCQA and 1,000 MMLU examples.")
    rng = random.Random(42)
    rng.shuffle(mmlu)
    train = medical[:3600] + mmlu[:900]
    validation = medical[3600:4000] + mmlu[900:1000]
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation, medical[4000:4500]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("json_datasets"))
    args = parser.parse_args()
    from datasets import load_dataset

    dataset = load_dataset("openlifescienceai/medmcqa", revision=MEDMCQA_REVISION, split="train")
    medical = []
    for example in dataset.shuffle(seed=42):
        row = format_example(example, "medmcqa")
        if row is not None:
            medical.append(row)
        if len(medical) == 4500:
            break

    mmlu = []
    for subject in MMLU_TASKS:
        dataset = load_dataset("cais/mmlu", subject, revision=MMLU_REVISION, split="test")
        for example in dataset:
            row = format_example(example, "mmlu")
            if row is not None:
                mmlu.append(row)

    splits = split_examples(medical, mmlu)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("train", "val", "test"), splits):
        path = args.output_dir / f"my_{name}.jsonl"
        temp = path.with_suffix(".jsonl.tmp")
        with temp.open("w", encoding="utf-8") as out:
            for row in rows:
                record = row if name == "test" else {"messages": row["messages"]}
                print(json.dumps(record), file=out)
        temp.replace(path)
        print(f"{path}: {len(rows)} examples")


if __name__ == "__main__":
    main()
