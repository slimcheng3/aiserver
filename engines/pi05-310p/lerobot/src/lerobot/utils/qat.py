import argparse
import logging
import re
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn


def parse_hisi_om_log(log_file_path):
    op_pattern = re.compile(r"Op\[(/[\w/\.]+/Conv)\]")
    weight_scale_pattern = re.compile(r"Weight\[\d+\] Scale\[([\d\.e+-]+)\]")

    layer_weight_scale = {}
    current_layer = None

    with open(log_file_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            op_match = op_pattern.search(line)
            if op_match:
                current_layer = op_match.group(1)
            if current_layer and "Weight" in line and "Scale" in line:
                scale_match = weight_scale_pattern.search(line)
                if scale_match:
                    scale_value = float(scale_match.group(1))
                    layer_weight_scale[current_layer] = scale_value
                    current_layer = None

    layer_weight_scale = dict(layer_weight_scale)
    print(f"Parsed {len(layer_weight_scale)} layer scales from log")
    return layer_weight_scale


class QuantConstraint:
    def __init__(
        self, policy, accelerator, quant_param_min=5.96e-08, quant_param_max=1.31e05, hisi_log_path=None
    ):
        self.policy = policy
        self.accelerator = accelerator
        self.quant_param_min = quant_param_min
        self.quant_param_max = quant_param_max
        self.violation_log = defaultdict(list)
        self._target_modules = None
        self.layer_weight_scale = {}

        if hisi_log_path:
            try:
                self.layer_weight_scale = parse_hisi_om_log(hisi_log_path)
            except Exception as e:
                logging.warning(f"Failed to parse hisi log, falling back to dynamic scale: {e}")

    def _get_all_weighted_modules(self):
        raw_model = self.accelerator.unwrap_model(self.policy, keep_fp32_wrapper=True)
        model = raw_model.model
        target_modules = {}
        for name, module in model.named_modules():
            if hasattr(module, "weight") and module.weight is not None:
                target_modules[name] = module
        return target_modules

    def _calculate_layer_scale_dynamically(self, module_weights):
        quant_range = 2047 - (-2048)
        weights_min = torch.min(module_weights).item()
        weights_max = torch.max(module_weights).item()
        return (weights_max - weights_min) / (quant_range + 1e-15)

    def clip_weights(self):
        if self._target_modules is None:
            self._target_modules = self._get_all_weighted_modules()
            if not self._target_modules:
                logging.warning("No weighted modules matched for quant clipping")
                return

        with torch.no_grad(), self.accelerator.autocast():
            for name, module in self._target_modules.items():
                weights = module.weight.data
                device = weights.device
                if not torch.is_floating_point(weights):
                    weights = weights.float()

                if name in self.layer_weight_scale:
                    weight_scale = self.layer_weight_scale[name]
                else:
                    weight_scale = self._calculate_layer_scale_dynamically(weights)
                    self.layer_weight_scale[name] = weight_scale

                actual_min = self.quant_param_min * weight_scale
                actual_max = self.quant_param_max * weight_scale

                abs_weights = torch.abs(weights)
                below_min_mask = (abs_weights < actual_min) & (abs_weights > 1e-15)
                if torch.any(below_min_mask):
                    weights[below_min_mask] = torch.sign(weights[below_min_mask]) * actual_min

                above_max_mask = abs_weights > actual_max
                if torch.any(above_max_mask):
                    weights[above_max_mask] = torch.sign(weights[above_max_mask]) * actual_max

                module.weight.data = weights.to(device)


def check_quant_range_violations(model, quant_min=0.008, quant_max=1.31e05, device="cpu"):
    violation_info = {}
    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.weight is not None:
            weight = module.weight.detach().to(device)
            abs_weight = torch.abs(weight)
            below_min = ((abs_weight < quant_min) & (abs_weight > 0)).sum().item()
            above_max = (abs_weight > quant_max).sum().item()
            if below_min > 0 or above_max > 0:
                violation_info[name] = {
                    "layer_type": str(type(module)),
                    "weight_shape": tuple(weight.shape),
                    "total_weights": weight.numel(),
                    "below_min": {"count": below_min},
                    "above_max": {"count": above_max},
                    "weight_stats": {
                        "abs_min": abs_weight.min().item(),
                        "abs_max": abs_weight.max().item(),
                        "abs_mean": abs_weight.mean().item(),
                    },
                }
    return violation_info


def save_violation_report(violation_info, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(f"Found {len(violation_info)} violating layers\n\n")
        for name, info in violation_info.items():
            f.write(f"Layer: {name}\n")
            f.write(f"  Type: {info['layer_type']}\n")
            f.write(f"  Shape: {info['weight_shape']}\n")
            f.write(f"  Total weights: {info['total_weights']}\n")
            f.write(f"  Below min: {info['below_min']['count']}\n")
            f.write(f"  Above max: {info['above_max']['count']}\n")
            f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check model quant range violations")
    parser.add_argument("--model_path", type=str, help="Model training config path")
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    args = parser.parse_args()
    print(args.model_path)
