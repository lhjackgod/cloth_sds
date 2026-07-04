"""Rule-based garment prompt parser.

Paper reproduction note: ClotheDreamer uses ChatGPT to infer garment IDs from
text. This module is the deterministic fallback and returns the same kind of
structured plan: garment prompt, body-part IDs, looseness, and material hints.
"""

from __future__ import annotations

from dataclasses import dataclass, field

UPPER_KEYWORDS = ("shirt", "t-shirt", "jacket", "coat", "hoodie", "sweater", "blouse", "top", "vest")
LOWER_KEYWORDS = ("pants", "jeans", "trousers", "shorts", "leggings")
DRESS_KEYWORDS = ("dress", "gown", "skirt")
LONG_SLEEVE_KEYWORDS = ("long sleeve", "jacket", "coat", "hoodie", "sweater")
SHORT_SLEEVE_KEYWORDS = ("short sleeve", "t-shirt", "tshirt", "tee")
LOOSE_KEYWORDS = ("loose", "puffer", "oversized", "wide", "flowing", "gown", "dress", "skirt", "coat")
METALLIC_KEYWORDS = ("metallic", "metal", "silver", "gold", "chrome")


@dataclass
class GarmentParseResult:
    upper: bool = False
    lower: bool = False
    dress: bool = False
    long_sleeve: bool = False
    short_sleeve: bool = False
    loose: bool = False
    metallic: bool = False
    upper_type: str = "none"
    lower_type: str = "none"
    selected_body_part_ids: list[str] = field(default_factory=list)
    whole_prompt: str = ""
    garment_prompt: str = ""
    parser: str = "rule"


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _upper_type(text: str) -> str:
    for name in ("puffer jacket", "jacket", "coat", "hoodie", "sweater", "vest", "t-shirt", "shirt", "blouse", "top"):
        if name in text:
            return "jacket" if name == "puffer jacket" else name.replace("-", "")
    return "upper" if _has_any(text, UPPER_KEYWORDS) else "none"


def _lower_type(text: str) -> str:
    for name in ("jeans", "pants", "trousers", "shorts", "leggings"):
        if name in text:
            return name
    return "lower" if _has_any(text, LOWER_KEYWORDS) else "none"


def selected_parts_from_attributes(*, upper: bool, lower: bool, dress: bool, long_sleeve: bool, short_sleeve: bool, upper_type: str, lower_type: str) -> list[str]:
    parts: list[str] = []
    if upper:
        parts.append("torso")
        if long_sleeve:
            parts.extend(["left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm"])
        elif short_sleeve or upper_type in {"tshirt", "shirt"}:
            parts.extend(["left_upper_arm", "right_upper_arm"])
        elif upper_type in {"jacket", "coat", "hoodie", "sweater"}:
            parts.extend(["left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm"])
        if upper_type == "hoodie":
            parts.append("neck")
    if lower:
        parts.extend(["pelvis", "left_thigh", "right_thigh"])
        if lower_type not in {"shorts"}:
            parts.extend(["left_calf", "right_calf"])
    if dress:
        parts.extend(["torso", "pelvis", "left_thigh", "right_thigh", "left_calf", "right_calf"])
    if not parts:
        parts = ["torso", "pelvis"]
    return sorted(set(parts))


def parse_garment_prompt(prompt: str) -> GarmentParseResult:
    text = " ".join(prompt.lower().split())
    garment_prompt = text.split("wearing", 1)[1].strip(" ,.") if "wearing" in text else text
    upper = _has_any(text, UPPER_KEYWORDS)
    lower = _has_any(text, LOWER_KEYWORDS)
    dress = _has_any(text, DRESS_KEYWORDS)
    if dress:
        upper = True
        lower = True
    long_sleeve = _has_any(text, LONG_SLEEVE_KEYWORDS)
    short_sleeve = _has_any(text, SHORT_SLEEVE_KEYWORDS)
    upper_type = _upper_type(text)
    lower_type = _lower_type(text)
    part_ids = selected_parts_from_attributes(
        upper=upper,
        lower=lower,
        dress=dress,
        long_sleeve=long_sleeve,
        short_sleeve=short_sleeve,
        upper_type=upper_type,
        lower_type=lower_type,
    )
    return GarmentParseResult(
        upper=upper,
        lower=lower,
        dress=dress,
        long_sleeve=long_sleeve,
        short_sleeve=short_sleeve,
        loose=_has_any(text, LOOSE_KEYWORDS),
        metallic=_has_any(text, METALLIC_KEYWORDS),
        upper_type=upper_type,
        lower_type=lower_type,
        selected_body_part_ids=part_ids,
        whole_prompt=prompt,
        garment_prompt=garment_prompt or prompt,
        parser="rule",
    )
