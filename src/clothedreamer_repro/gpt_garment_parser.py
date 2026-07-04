"""Optional GPT-backed garment parser.

Default reproduction should remain runnable offline, so this module falls back to
rule parsing unless `use_gpt=True`, the `openai` package is installed, and
`OPENAI_API_KEY` is available. The output is normalized to GarmentParseResult.
"""

from __future__ import annotations

import json
import os

from .garment_parser import GarmentParseResult, parse_garment_prompt, selected_parts_from_attributes

SYSTEM_PROMPT = """You parse clothing prompts for ClotheDreamer-style 3D garment generation.
Return strict JSON with these keys: upper, lower, dress, long_sleeve, short_sleeve,
loose, metallic, upper_type, lower_type, garment_prompt. Do not include prose."""


def _normalize(prompt: str, data: dict, parser_name: str) -> GarmentParseResult:
    upper = bool(data.get("upper", False))
    lower = bool(data.get("lower", False))
    dress = bool(data.get("dress", False))
    if dress:
        upper = True
        lower = True
    long_sleeve = bool(data.get("long_sleeve", False))
    short_sleeve = bool(data.get("short_sleeve", False))
    upper_type = str(data.get("upper_type", "upper" if upper else "none"))
    lower_type = str(data.get("lower_type", "lower" if lower else "none"))
    parts = selected_parts_from_attributes(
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
        loose=bool(data.get("loose", False)),
        metallic=bool(data.get("metallic", False)),
        upper_type=upper_type,
        lower_type=lower_type,
        selected_body_part_ids=parts,
        whole_prompt=prompt,
        garment_prompt=str(data.get("garment_prompt", prompt)),
        parser=parser_name,
    )


def parse_garment_prompt_gpt(prompt: str, model: str = "gpt-4.1-mini", use_gpt: bool = False) -> GarmentParseResult:
    if not use_gpt or not os.environ.get("OPENAI_API_KEY"):
        return parse_garment_prompt(prompt)
    try:
        from openai import OpenAI

        client = OpenAI()
        response = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        text = response.output_text
        return _normalize(prompt, json.loads(text), parser_name=f"gpt:{model}")
    except Exception:
        # Keep training scripts robust: GPT parsing is a convenience, not a hard dependency.
        return parse_garment_prompt(prompt)
