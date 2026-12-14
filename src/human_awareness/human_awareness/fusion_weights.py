"""The design doc's `fusion_weights` file (requirement AW-14): one YAML
mapping with the weight of every awareness evidence source, loaded into
`AwarenessAggregator`'s `weight_*` arguments. Range checks stay in
`AwarenessAggregator`; this only checks that the file names exactly the
known sources."""

import yaml

# fusion_weights.yaml key -> AwarenessAggregator keyword argument.
FUSION_WEIGHT_KEYS = {
    "iris": "weight_iris",
    "head": "weight_head",
    "reaction": "weight_reaction",
    "gesture": "weight_gesture",
    "proximity_prior": "weight_prior",
}


def parse_fusion_weights(data) -> dict[str, float]:
    """A parsed fusion_weights mapping -> `AwarenessAggregator` kwargs.
    Every source must be given, and nothing else: a missing or misspelt key
    is an error rather than a silent default."""
    if not isinstance(data, dict):
        raise ValueError(f"fusion_weights must be a mapping of source -> weight, got {type(data).__name__}")
    unknown = sorted(set(data) - set(FUSION_WEIGHT_KEYS))
    missing = sorted(set(FUSION_WEIGHT_KEYS) - set(data))
    if unknown or missing:
        raise ValueError(f"fusion_weights: unknown sources {unknown}, missing sources {missing}")
    kwargs = {}
    for key, kwarg in FUSION_WEIGHT_KEYS.items():
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"fusion_weights: {key} must be a number, got {value!r}")
        kwargs[kwarg] = float(value)
    return kwargs


def load_fusion_weights(path: str) -> dict[str, float]:
    with open(path, encoding="utf-8") as f:
        return parse_fusion_weights(yaml.safe_load(f))
