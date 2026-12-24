"""clickformer: Southern Africa-native dual-mode (streaming + offline) CPU-ONNX ASR."""

from __future__ import annotations

__version__ = "0.1.0"

# 4 Southern African linguistic regimes for Module 3 (50 Hz Soft-MoE).
# Code-switched utterances use `REGIME_IGNORE_INDEX` (-100) so the router blends
# experts freely frame-by-frame during CS while monolingual utterances receive
# light auxiliary regime supervision (`lambda_reg = 0.05`).
REGIME_NAMES: tuple[str, ...] = (
    "nguni_conjunctive",         # 0: zul, xho, ssw, nbl, nde (~11% spaces)
    "sotho_venda_tsonga_disj",   # 1: nso, sot, tsn, tso, ven (~18% spaces)
    "khoe_click_tonal",          # 2: naq (20 clicks + 4 lexical tones)
    "germanic_urban_cs",         # 3: afr, eng + urban borrowings
)
REGIME_IGNORE_INDEX: int = -100
LANG_IGNORE_INDEX: int = -100

# Canonical 13 target languages (ISO 639-3).
# South African isiNdebele (`nbl`) and Zimbabwean Northern Ndebele (`nde`) are
# explicitly kept distinct throughout manifests, training, and evaluation.
TARGET_LANGUAGES: dict[str, dict[str, object]] = {
    "zul": {"name": "isiZulu", "iso639_1": "zu", "click": True, "family": "nguni", "regime_id": 0},
    "xho": {"name": "isiXhosa", "iso639_1": "xh", "click": True, "family": "nguni", "regime_id": 0},
    "ssw": {"name": "siSwati", "iso639_1": "ss", "click": True, "family": "nguni", "regime_id": 0},
    "nde": {
        "name": "Northern / Zimbabwean Ndebele",
        "iso639_1": "nd",
        "click": True,
        "family": "nguni",
        "regime_id": 0,
    },
    "nbl": {
        "name": "isiNdebele (South African)",
        "iso639_1": "nr",
        "click": True,
        "family": "nguni",
        "regime_id": 0,
    },
    "nso": {
        "name": "Sepedi (Northern Sotho)",
        "iso639_1": None,
        "click": False,
        "family": "sotho_tswana",
        "regime_id": 1,
    },
    "sot": {
        "name": "Sesotho (Southern Sotho)",
        "iso639_1": "st",
        "click": True,
        "family": "sotho_tswana",
        "regime_id": 1,
    },
    "tsn": {
        "name": "Setswana",
        "iso639_1": "tn",
        "click": False,
        "family": "sotho_tswana",
        "regime_id": 1,
    },
    "tso": {
        "name": "Xitsonga",
        "iso639_1": "ts",
        "click": False,
        "family": "tsonga",
        "regime_id": 1,
    },
    "ven": {
        "name": "Tshivenda",
        "iso639_1": "ve",
        "click": False,
        "family": "venda",
        "regime_id": 1,
    },
    "naq": {
        "name": "Khoekhoegowab",
        "iso639_1": None,
        "click": True,
        "family": "khoe",
        "regime_id": 2,
    },
    "afr": {
        "name": "Afrikaans",
        "iso639_1": "af",
        "click": False,
        "family": "germanic",
        "regime_id": 3,
    },
    "eng": {
        "name": "South African English",
        "iso639_1": "en",
        "click": False,
        "family": "germanic",
        "regime_id": 3,
    },
}

LANG_ALIAS_TO_ISO3: dict[str, str] = {
    "zul": "zul",
    "xho": "xho",
    "ssw": "ssw",
    "nde": "nde",
    "naq": "naq",
    "nbl": "nbl",
    "afr": "afr",
    "eng": "eng",
    "nso": "nso",
    "sot": "sot",
    "tsn": "tsn",
    "tso": "tso",
    "ven": "ven",
    "zu": "zul",
    "zu_za": "zul",
    "zulu": "zul",
    "isizulu": "zul",
    "xh": "xho",
    "xh_za": "xho",
    "xhosa": "xho",
    "isixhosa": "xho",
    "ss": "ssw",
    "ss_za": "ssw",
    "swati": "ssw",
    "siswati": "ssw",
    "nd": "nde",
    "nd_zw": "nde",
    "zimbabwean_ndebele": "nde",
    "northern_ndebele": "nde",
    "nama": "naq",
    "damara": "naq",
    "khoekhoe": "naq",
    "khoekhoegowab": "naq",
    "nr": "nbl",
    "nr_za": "nbl",
    "nbl_za": "nbl",
    "isindebele": "nbl",
    "southern_ndebele": "nbl",
    "af": "afr",
    "af_za": "afr",
    "afrikaans": "afr",
    "en": "eng",
    "en_za": "eng",
    "en-za": "eng",
    "eng_za": "eng",
    "eng-za": "eng",
    "en_us": "eng",
    "english": "eng",
    "nso_za": "nso",
    "sepedi": "nso",
    "northern_sotho": "nso",
    "pedi": "nso",
    "st": "sot",
    "st_za": "sot",
    "sot_za": "sot",
    "sesotho": "sot",
    "southern_sotho": "sot",
    "tn": "tsn",
    "tn_za": "tsn",
    "tsn_za": "tsn",
    "set": "tsn",
    "setswana": "tsn",
    "tswana": "tsn",
    "ts": "tso",
    "ts_za": "tso",
    "tso_za": "tso",
    "xitsonga": "tso",
    "tsonga": "tso",
    "ve": "ven",
    "ve_za": "ven",
    "ven_za": "ven",
    "tshivenda": "ven",
    "venda": "ven",
}


def canonicalize_lang(code: str) -> str:
    """Normalize a language code or name to one of the 13 canonical ISO 639-3 codes."""
    key = code.strip().lower().replace(" ", "_")
    if key in LANG_ALIAS_TO_ISO3:
        return LANG_ALIAS_TO_ISO3[key]
    raise ValueError(
        f"Unknown language code {code!r}. Expected one of {sorted(TARGET_LANGUAGES)} "
        "or a recognized alias."
    )


def lang_to_regime_id(code: str | None, *, is_code_switched: bool = False) -> int:
    """Map a language code to its Module 3 Soft-MoE regime ID (0..3), or -100 for CS."""
    if is_code_switched or code is None:
        return REGIME_IGNORE_INDEX
    iso = canonicalize_lang(code)
    return int(TARGET_LANGUAGES[iso]["regime_id"])  # type: ignore[arg-type]


# Canonical 13-language ordering for SWITCH-CORE 50 Hz `Frame-LAL` head (`1024 -> 13`).
TARGET_LANG_LIST: tuple[str, ...] = tuple(TARGET_LANGUAGES.keys())
LANG_TO_ID: dict[str, int] = {code: idx for idx, code in enumerate(TARGET_LANG_LIST)}
ID_TO_LANG: dict[int, str] = {idx: code for idx, code in enumerate(TARGET_LANG_LIST)}


def lang_to_id(code: str | None, *, is_code_switched: bool = False) -> int:
    """Map a language code to its canonical 13-language ID (`0..12`), or `-100` for CS/empty."""
    if is_code_switched or code is None:
        return LANG_IGNORE_INDEX
    iso = canonicalize_lang(code)
    return LANG_TO_ID[iso]
