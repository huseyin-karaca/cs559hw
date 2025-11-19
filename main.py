
import argparse
import json
from copy import deepcopy
from typing import Any, Dict, Iterable
import yaml
from train import train


def deep_update(config: Dict[str, Any], key_path: str, value: Any):
    keys = key_path.split(".")
    cur = config
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value

def load_config(cfg_path: str):
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)
def _parse_value(value: str):
    try:
        return json.loads(value)
    except Exception:
        pass
    low = value.lower()
    if low in {"true", "false"}:
        return low == "true"
    try:
        return int(value)
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        pass
    return value


def apply_overrides(cfg: Dict[str, Any], overrides: Iterable[str]):
    if not overrides:
        return cfg
    cfg = deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            continue
        key, val = item.split("=", 1)
        deep_update(cfg, key, _parse_value(val))
    return cfg

def build_argparser():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("overrides", nargs=argparse.REMAINDER)
    return p

def main():
    parser = build_argparser()
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args.overrides)
    print("Training Configuration:")
    print("=" * 80)
    print(yaml.dump(cfg, sort_keys=False))
    print("=" * 80)
    run_dir = train(cfg)
    print("\n" + "=" * 80)
    print(f"Training complete! Results saved to: {run_dir}")
    print("=" * 80)

if __name__ == "__main__":
    main()
