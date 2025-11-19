import argparse
import os
import sys
import time
from typing import Dict, List, Any
from copy import deepcopy

import yaml

from train import train

def load_experiments_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def merge_configs(base_cfg: Dict, override_cfg: Dict):
    result = deepcopy(base_cfg)
    for key, value in override_cfg.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result

def run_experiments(experiments_config: Dict):
    base_config_path = experiments_config.get("base_config", "config.yaml")
    print(f"Loading base configuration from the conf file: {base_config_path}")
    with open(base_config_path, "r") as f:
        base_cfg = yaml.safe_load(f)
    experiments = experiments_config.get("experiments", [])
    print(f"Running {len(experiments)} experiments")
    results = []
    
    for i, exp in enumerate(experiments, 1):
        exp_name = exp.get("name", f"experiment_{i}")
        print(f"Experiment {i}/{len(experiments)}: {exp_name}")
        exp_cfg = merge_configs(base_cfg, exp.get("config", {}))
        if "experiment" not in exp_cfg:
            exp_cfg["experiment"] = {}
        exp_cfg["experiment"]["name"] = exp_name
        print("\nExperiment configuration overrides:")
        print(yaml.dump(exp.get("config", {}), sort_keys=False))
        try:
            start_time = time.time()
            run_dir = train(exp_cfg)
            elapsed_time = time.time() - start_time
            results.append({
                "name": exp_name,
                "status": "success",
                "run_dir": run_dir,
                "time": elapsed_time
            })
            print(f"\nExperiment '{exp_name}' completed in {elapsed_time:.1f}s")
            print(f" Results saved to: {run_dir}")
            
        except Exception as e:
            print(f"\nExperiment '{exp_name}' failed with error:")
            print(f"  {type(e).__name__}: {e}")
            
            results.append({
                "name": exp_name,
                "status": "failed",
                "error": str(e)
            })
            
            continue
    
def build_argparser():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiments", required=True)
    return p
def main():
    parser = build_argparser()
    args = parser.parse_args()
    experiments_config = load_experiments_config(args.experiments)
    run_experiments(experiments_config)

if __name__ == "__main__":
    main()
