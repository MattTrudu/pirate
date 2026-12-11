"""Scientific compatibility for saved and in-memory offline producers.

Every actual config/plan pair must also pass native reconstruction. This key
only reconciles operational capacity in otherwise compatible reconstructed
plans; it is not a substitute for that validation or for map-shape checks.
"""
import json

import yaml


def canonical_producer_key(config_yaml, plan_yaml, dcores, argmax_encoding):
    """Return a stable comparison key allowing only effective beam capacity.

    ``mega_ringbuf`` and ``dedispersion_outputs`` are resource/bandwidth
    diagnostics, not decoder geometry; native ``from_yaml`` likewise does not
    use these diagnostics. Their effective beam capacity naturally differs
    between assignments. All remaining plan fields and all configuration
    fields except ``beams_per_gpu`` must agree, including batch/active counts.
    """
    config = yaml.safe_load(config_yaml)
    plan = yaml.safe_load(plan_yaml)
    if not isinstance(config, dict) or not isinstance(plan, dict):
        raise ValueError("producer config and plan must be YAML mappings")
    for name, value in (("config", config), ("plan", plan)):
        capacity = value.get("beams_per_gpu")
        if type(capacity) is not int or capacity <= 0:
            raise ValueError(f"producer {name} beams_per_gpu must be positive")
    if config["beams_per_gpu"] != plan["beams_per_gpu"]:
        raise ValueError("producer config/plan beams_per_gpu disagree")
    config.pop("beams_per_gpu")
    plan.pop("beams_per_gpu")
    plan.pop("mega_ringbuf", None)
    plan.pop("dedispersion_outputs", None)
    if not isinstance(argmax_encoding, str) or not argmax_encoding:
        raise ValueError("producer argmax encoding must be nonempty")
    return json.dumps(dict(config=config, plan=plan,
                           dcores=[int(value) for value in dcores],
                           argmax_encoding=argmax_encoding),
                      sort_keys=True, separators=(",", ":"), allow_nan=False)
