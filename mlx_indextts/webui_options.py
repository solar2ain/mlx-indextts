"""Expose the synthesis options with shared browser and server validation."""

from math import isfinite

from mlx_indextts.generation_options import PADDING_MODES
from mlx_indextts.model_version import V25_LANGUAGES
from mlx_indextts.qwen_emotion import EMOTION_ORDER

# The last two groups are only supported by newer engines.
GROUPS = {
    "delivery": "分段和语速",
    "sampling": "GPT 采样",
    "runtime": "模型和日志",
    "acoustics": "声学生成",
    "v25": "语言和时长（2.5 only）",
}

# Key, label, group, minimum, integer, CLI default, optional maximum.
NUMBERS = (
    ("speed", "语速", "delivery", .5, False, 1, 2),
    ("interval-silence", "段间停顿（毫秒）", "delivery", 0, True, 200, None),
    ("segment-overlap", "段间交叠（毫秒）", "delivery", 0, True, 50, None),
    ("max-text-tokens", "每段文本 token 上限", "delivery", 1, True, 120, None),
    ("max-tokens", "每段声学 token 上限", "delivery", 1, True, "由模型决定", None),
    ("temperature", "温度", "sampling", 0, False, "1.5: 1.0 / 2.x: 0.8", None),
    ("top-p", "Top-p", "sampling", 0, False, .8, 1),
    ("top-k", "Top-k", "sampling", 0, True, 30, None),
    ("repetition-penalty", "重复惩罚", "sampling", .000001, False, 10, None),
    ("seed", "随机种子", "sampling", 0, True, "随机", 2**32 - 1),
    ("memory-limit", "MLX 计算内存目标（GiB）", "runtime", 0, False, "由模型决定", None),
    ("diffusion-steps", "扩散步数", "acoustics", 1, True, 25, None),
    ("cfg-rate", "CFG 强度", "acoustics", 0, False, .7, None),
    ("emo-alpha", "情绪强度", "acoustics", 0, False, .6, 1),
    ("duration-factor", "模型时长倍率", "v25", .000001, False, 1, None),
)
CHOICES = {
    "quantize": ("GPT 量化", "runtime", ("fp32", "8", "4"), "fp32"),
    "padding": ("填充模式", "runtime", PADDING_MODES, "mlx"),
    "language": ("合成语言", "v25", ("auto", *V25_LANGUAGES), "auto"),
    "logs": ("CLI 日志", "runtime", ("verbose", "normal", "quiet"), "verbose"),
}


def supported(group: str, version: str) -> bool:
    return (group != "acoustics" or version != "1.5") and (group != "v25" or version == "2.5")


def schema() -> list[dict]:
    return [
        {
            "id": group,
            "name": name,
            "fields": [
                dict(id=key, label=label, min=low, max=high, default=default, integer=integer)
                for key, label, field_group, low, integer, default, high in NUMBERS
                if field_group == group
            ] + [
                dict(id=key, label=label, choices=choices, default=default)
                for key, (label, field_group, choices, default) in CHOICES.items()
                if field_group == group
            ],
        }
        for group, name in GROUPS.items()
    ]


def arguments(data: dict, version: str, *, speaker: bool = False) -> list[str]:
    args = []
    for key, label, group, low, integer, _, high in NUMBERS:
        value = data.get(key)
        if value is None or not supported(group, version) or (speaker and key != "memory-limit"):
            continue
        valid_type = type(value) is int if integer else type(value) in (int, float)
        if not valid_type or not isfinite(value) or value < low or (high is not None and value > high):
            raise ValueError(f"{label}超出范围。")
        args.extend([f"--{key}", str(value)])
    cache_limit = data.get("cache-limit")
    if cache_limit is not None:
        if type(cache_limit) not in (int, float) or not isfinite(cache_limit) or cache_limit < 0:
            raise ValueError("MLX 缓存上限超出范围。")
        args.extend(["--cache-limit", str(cache_limit)])
    if speaker:
        return args
    for key, (label, group, choices, default) in CHOICES.items():
        if not supported(group, version):
            continue
        value = data.get(key, default)
        if value not in choices:
            raise ValueError(f"{label}无效。")
        if key != "logs":
            args.extend([f"--{key}", value])
        elif value != "normal":
            args.append(f"--{value}")
    return args


def emotion_arguments(mode: str, data: dict, version: str) -> list[str]:
    if version == "1.5" or mode == "reference":
        return []
    if mode in EMOTION_ORDER:
        return ["--emotion", mode]
    if mode == "mix":
        weights = data.get("weights")
        if not isinstance(weights, dict):
            raise ValueError("请输入情绪混合权重。")
        parts = []
        for name in EMOTION_ORDER:
            weight = weights.get(name, 0)
            if type(weight) not in (int, float) or not 0 <= weight <= 1:
                raise ValueError("情绪权重须在 0 到 1 之间。")
            if weight:
                parts.append(f"{name}:{weight}")
        if parts:
            return [f"--emotion={','.join(parts)}"]
        raise ValueError("情绪混合至少需要一个大于 0 的权重。")
    raise ValueError("所选模型不支持该情绪模式。")
