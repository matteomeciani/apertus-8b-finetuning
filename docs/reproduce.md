# Reproduce the experiment

Run the commands from the repository root on a Linux GPU cluster. The original training job used three Alps nodes with four GH200 GPUs each. Evaluation uses one GPU. The historical run used the CSCS PyTorch uenv `pytorch/v2.6.0:v1`. The Python requirements here are a reconstruction of the environment. The evaluation logs record Transformers 4.57.3.

## Prepare the environment

On Alps, enter the PyTorch uenv before creating the virtual environment. Set `HF_HOME` to storage shared by the login and compute nodes. The configured attention backend requires a CUDA-compatible Flash Attention 2 installation.

```bash
uenv image pull pytorch/v2.6.0:v1
uenv start pytorch/v2.6.0:v1 --view=default
python -m venv .venv --system-site-packages
source .venv/bin/activate
export HF_HOME="$PWD/huggingface_cache"
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation git+https://github.com/nickjbrowning/XIELU
python -c 'import flash_attn'
```

If the image lacks Flash Attention, build it against the cluster's PyTorch and CUDA with `python -m pip install --no-build-isolation flash-attn`.

## Download the model and prepare the data

Run these commands on a node with network access. Data preparation pins both dataset revisions, filters MedMCQA explanations shorter than 100 characters, and shuffles with seed 42. It creates 4,500 training rows, 500 validation rows and 500 MedMCQA evaluation rows in `json_datasets/`. The mixed training set includes MMLU test questions to reproduce the original coursework. Use the separate MedMCQA set for the matched comparison.

```bash
hf download swiss-ai/Apertus-8B-Instruct-2509 \
  --revision cdb3e4f4ad41e0cc394bb92c302ac2eed57e9586
python prepare_data.py
```

## Train

Set `SLURM_ACCOUNT` to your allocation. Submit from this directory with the virtual environment active. Adapt the partition and uenv options to your cluster. The launcher runs one Accelerate process manager per node and uses DeepSpeed ZeRO-3, bfloat16 and gradient accumulation. The adapter saved at the end is selected by validation loss.

```bash
sbatch --account="$SLURM_ACCOUNT" --partition=normal \
  --uenv=pytorch/v2.6.0:v1 --view=default scripts/train.sbatch
```

The default [configuration](../configs/best-single.yaml) matches the hyperparameters of the report's best single checkpoint (run 21). The saved adapter goes in `outputs/run-21/`. To inspect another run, print its configuration. To launch it, pass its ID to the same batch script.

```bash
python scripts/sweep_config.py 12
sbatch --account="$SLURM_ACCOUNT" --partition=normal \
  --uenv=pytorch/v2.6.0:v1 --view=default scripts/train.sbatch 12
```

The [sweep table](../configs/sweep.csv) preserves the original IDs 0 through 35. Each ID has a separate output directory.

## Evaluate

After the adapter is available, submit both commands. They score the same 500 MedMCQA questions with greedy decoding, a 512-token generation limit, and the same answer parser. Responses without a parseable answer count as incorrect. Each JSON output records the numerator, denominator, accuracy, and parse failures.

```bash
sbatch --account="$SLURM_ACCOUNT" --partition=normal \
  --uenv=pytorch/v2.6.0:v1 --view=default scripts/evaluate.sbatch \
  --output outputs/medmcqa-base.json

sbatch --account="$SLURM_ACCOUNT" --partition=normal \
  --uenv=pytorch/v2.6.0:v1 --view=default scripts/evaluate.sbatch \
  --adapter outputs/run-21 --output outputs/medmcqa-adapter.json
```

Use `--benchmark mmlu` to evaluate the first 100 questions in each of the six historical subjects. That score is affected by overlap with training. The [historical scores](../results/historical-mmlu.csv) come from Table 2 of the [course report](../LSAIE_Project.pdf). The [loss chart](../plots/training-validation-loss.png) uses the observed steps in the [three-epoch log excerpt](../results/three-epoch.log). Its run time is independent of the checkpoint comparison.

## Credits

The training entry point adapts the Swiss AI recipes and retains the Hugging Face copyright header. Its [Apache 2.0 license](licenses/Apache-2.0.txt) is included here.
