"""Print a training configuration for one of the 36 original sweep runs."""
import argparse
import csv
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int, choices=range(36), metavar="0..35")
    run_id = parser.parse_args().run_id
    configs = Path(__file__).resolve().parents[1] / "configs"
    config = yaml.safe_load((configs / "best-single.yaml").read_text())
    with (configs / "sweep.csv").open() as source:
        runs = {int(row.pop("id")): row for row in csv.DictReader(source)}
    for key, value in runs[run_id].items():
        config[key] = type(config[key])(value)
    config["output_dir"] = f"outputs/run-{run_id:02d}"
    print(yaml.safe_dump(config, sort_keys=False), end="")


if __name__ == "__main__":
    main()
