"""Stable labels shared by training, inference, and future product modules."""

ACTION_LABELS: tuple[str, ...] = (
    "background",
    "serve",
    "receive",
    "set",
    "attack",
    "block",
    "dig",
)

UNDERHAND_PASS_LABEL = "underhand_pass"
VISUAL_ACTION_LABELS: tuple[str, ...] = (
    "background",
    "serve",
    UNDERHAND_PASS_LABEL,
    "set",
    "attack",
    "block",
)
VISUAL_LABEL_MAP: dict[str, str] = {
    "receive": UNDERHAND_PASS_LABEL,
    "dig": UNDERHAND_PASS_LABEL,
}
UNDERHAND_PASS_SEMANTIC_LABELS: frozenset[str] = frozenset(
    {"receive", "dig", UNDERHAND_PASS_LABEL}
)

BACKGROUND_LABEL = "background"
ACTION_LABEL_SCHEMA_VERSION = 2
CHECKPOINT_FORMAT_VERSION = 1
SAMPLING_CONTRACT = "center-nearest-frame-v1"


def to_visual_label(label: str) -> str:
    """Project semantic 7-class action labels into 6-class visual action labels."""
    return VISUAL_LABEL_MAP.get(label, label)
