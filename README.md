# Fine-tuning Apertus 8B for medical question answering

We fine-tuned Apertus 8B Instruct to answer multiple-choice medical exam questions using LoRA. On the Alps supercomputer, one run completed three epochs over 4,500 examples in **45 minutes on 12 NVIDIA GH200 GPUs**.

```mermaid
flowchart LR
    A["3,600 MedMCQA examples<br/>Answers with explanations"] --> C["LoRA fine-tuning<br/>Apertus 8B Instruct"]
    B["900 MMLU examples<br/>Answer letters"] --> C
    C --> D["Medical QA adapter"]
    D --> E["Evaluation across<br/>6 MMLU subjects"]
```

## Results

On 600 questions across six medical and biology MMLU subjects, our best single LoRA checkpoint improved on base Apertus in **all six subjects**. Average accuracy rose from **64.17% to 69.8%**, putting it **6.3 percentage points ahead of Mistral 7B Instruct v0.3** (63.5%) in the project evaluation. The largest gain was in medical genetics, where the adapter answered **74 of 100 questions correctly**, up from 64, a **10-percentage-point gain**.

Training included questions from the same MMLU test splits, and the adapter had a higher generation limit than base Apertus. The report also gives a 71.5% average obtained by selecting the best adapter separately for each subject. A separate set of 500 MedMCQA questions is available for a matched evaluation. [Project report, Tables 2 and 3](LSAIE_Project.pdf)

![Training loss across three epochs, with validation loss falling from 2.90 to 1.80.](plots/training-validation-loss.png)

| Measurement | Result |
|---|---|
| Distributed training | 3 nodes × 4 GH200 GPUs |
| Training time for the logged three-epoch run | 45 min 9 s |
| Validation loss during that run | 2.90 at epoch 0.64 → 1.80 at epoch 2.51 |
| Historical MMLU accuracy, base model | 64.17% |
| Historical MMLU accuracy, best single adapter | 69.8% |

[Three-epoch log excerpt](results/three-epoch.log) · [Scores by subject](results/historical-mmlu.csv) · [Project report](LSAIE_Project.pdf) · [Additional training-loss plot](plots/loss_plot.pdf) · [Learning-rate schedule](plots/learning_rate_plot.pdf)

## Reproduce the experiment

[Cluster setup, training and evaluation](docs/reproduce.md) · [Best single-checkpoint configuration](configs/best-single.yaml) · [All 36 sweep configurations](configs/sweep.csv)

## My contribution

I worked on the supervised fine-tuning code, including model loading in `SFTTrainer`, updated the Slurm training jobs, and wrote the cluster setup guide.

This was an ETH Zürich Large-Scale AI Engineering team project by Matteo Meciani, Shubh Goel, and Dwij Dixit. The [original team repository](https://github.com/shubhgoel20/apertus-finetuning-recipes) contains the development history. We built on the [Swiss AI fine-tuning recipes](https://github.com/swiss-ai/apertus-finetuning-recipes).
