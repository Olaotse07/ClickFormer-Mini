"""Build and audit the protected 2,048 Click-Atomic SA SentencePiece tokenizer.

Supports either:
- Real manifest JSONL inputs (`--manifest path/to/train.jsonl`) in Phase 1, or
- Built-in 13-language + urban SA code-switching seed corpus (`--use-seed-corpus`) for Phase 0
  local CPU verification and unit testing.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from clickformer.tokenizer.build_sa_vocab import (
    TokenizerBuildConfig,
    audit_tokenizer,
    build_sa_tokenizer,
    load_sa_tokenizer,
)

# Built-in 13-language + SA urban code-switching seed corpus for Phase 0 local verification.
SEED_CORPUS_BY_LANG: dict[str, list[str]] = {
    "zul": [
        "sawubona unjani namhlanje ngicela uku-checka i-account yami ebhange",
        "abagibele ibhasi abagibeli abaningi baya emsebenzini ekuseni",
        "ngiyabonga kakhulu ngosizo lwakho ngicela ungisize ngokuxhumana",
        "ingqondo yomuntu iqala ukucabanga kahle uma eqaphela izinto ezibalulekile",
        "ukuxoxa nokucula nokugqoka izingubo ezintsha kuyajabulisa kakhulu",
        "ngi-late kancane kodwa ngizofika esibhedlela sase-khayelitsha ngokushesha",
    ],
    "xho": [
        "molo unjani ndicela ukuthetha nawe ngomsebenzi wesikolo",
        "abantwana bayaxoxa baxhentsa bacinga ngekamva labo elihle",
        "iqela labafundi liyaqala ukufunda incwadi entsha ngesiXhosa",
        "ndicela uku-checka i-account yam e-capitec nge-ewallet namhlanje",
        "uxolo ndixakekile kodwa ndizakufowuna ngomso ekuseni",
    ],
    "ssw": [
        "sawubona kunjani ekhaya ngiyacela kutsi ungisite ngaloku",
        "bantfwana bayacula bayaxoxa esikolweni sase-mbombela",
        "ngiyabonga kakhulu ngemsebenti lomuhle lowentile namuhla",
    ],
    "nbl": [
        "lotjhani kunjani namhlanjesi ngibawa ukukhuluma nawe",
        "abantwana bayafunda esikolweni bakhuluma isindebele kuhle",
        "ngithokoza khulu ngokusiza abantu emphakathini wethu",
    ],
    "nde": [
        "salibonani linjani lamuhla ngicela uncedo lwakho",
        "abantu koBulawayo bayaxoxa ngezindaba zansuku zonke",
        "ngiyabonga kakhulu ngokungisiza ukuqala lumsebenzi omutsha",
    ],
    "nso": [
        "thobela le kae lehono ke kgopela thušo ka tša sekolo",
        "batho ba bangwe ba šoma kudu go thuša setšhaba sa rena",
        "ke leboga kudu go bolela le lena ka tša maphelo le ditirelo",
    ],
    "sot": [
        "dumela o phela jwang kajeno ke kopa thuso ya hao",
        "bana ba qala ho bala dibuka tse ncha sekolong sa bona",
        "ke a leboha haholo ka mosebetsi o motle oo o o entseng",
    ],
    "tsn": [
        "dumelang lo tsogile jang gompieno ke kopa go bua le lona",
        "batho ba bangwe ba bereka kwa toropong ba thusa baagi",
        "re leboga thata ka tirisanommogo e ntle mo setshabeng sa rona",
    ],
    "tso": [
        "avuxeni mi njhani namuntlha ndzi kombela mpfuno wa n'wina",
        "vana va dyondza exikolweni ku tirha hi matimba siku rin'wana na rin'wana",
        "ndza khensa swinene hi ntirho lowunene lowu mi wu endleke",
    ],
    "ven": [
        "ndaa ri khou livhuwa nga maanḓa ḓuvha ḽa ṋamusi ḽi a takadza",
        "vhana vha khou guda tshikoloni vha ṱoḓa u vhala bugu ṅwaha uno",
        "ri khou humbela thuso ya mutakalo na tshumelo dza lushaka",
    ],
    "naq": [
        "ǃgâi tsēs matis ǀî hâ ǁnâ ǃhûb ai",
        "ǀkhom ǀgôas ǀhôa ǀnam ǀoa ǁkhā ǁgû ǁhō ǁnâ ǁae",
        "ǃkhō ǃgâi ǃhûb ǃnâ ǃoa ǂkhî ǂgâ ǂhâ ǂnû ǂoa",
        "!gâi ||nâ |î ≠nûs",
    ],
    "afr": [
        "goeie môre hoe gaan dit vandag ek wil 'n bietjie praat oor die wêreld",
        "tap op die screen dat die kamera mooi fokus en delete dit nè",
        "ons sê baie dankie vir al die mense wat gehelp het met die diens né",
        "hy het gesê dis 'n wonderlike dag om saam te werk aan die funksie",
        "die pasiënt het 'n afspraak by die kliniek en gebruik sy medisyne",
    ],
    "eng": [
        "good morning please check my account balance and next available function",
        "welcome to the south african clinic helpline how can we assist you today",
        "please verify your account number before the next transaction is processed",
        "the function works properly on standard cpu hardware without a gpu",
        "check the network connection and next message for your reference code",
        "can you check my account details and confirm the next appointment",
        "this function checks account status and sends the next update immediately",
    ],
}


def load_lines_from_manifests(manifest_paths: list[Path]) -> dict[str, list[str]]:
    lines_by_lang: dict[str, list[str]] = defaultdict(list)
    for mpath in manifest_paths:
        with mpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                lang = str(row.get("lang", "eng"))
                text = str(row.get("text", "")).strip()
                if text:
                    lines_by_lang[lang].append(text)
    return dict(lines_by_lang)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit 2,048 Click-Atomic SA tokenizer.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tokenizer_sa2048.yaml"),
        help="Path to tokenizer YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/tokenizer"),
        help="Output directory for sa2048.model, tokens.txt, vocab.json, and audit report.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        nargs="*",
        default=[],
        help="Optional JSONL manifest files with `lang` and `text` fields.",
    )
    parser.add_argument(
        "--use-seed-corpus",
        action="store_true",
        help="Use built-in 13-language + CS seed corpus (for Phase 0 local verification).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Optional override for vocab_size (useful on tiny seed corpora).",
    )
    args = parser.parse_args()

    cfg = TokenizerBuildConfig.from_yaml(args.config)
    if args.vocab_size is not None:
        cfg = TokenizerBuildConfig(
            vocab_size=args.vocab_size,
            model_type=cfg.model_type,
            character_coverage=cfg.character_coverage,
            input_sentence_size=cfg.input_sentence_size,
            khoekhoe_click_effluxes=cfg.khoekhoe_click_effluxes,
            nguni_click_clusters=cfg.nguni_click_clusters,
            guaranteed_sa_pieces=cfg.guaranteed_sa_pieces,
            required_chars=cfg.required_chars,
            exclude_from_subword_merges=cfg.exclude_from_subword_merges,
            add_dummy_prefix=cfg.add_dummy_prefix,
        )

    if args.manifest:
        corpus = load_lines_from_manifests(args.manifest)
    elif args.use_seed_corpus:
        # Repeat seed sentences to give Unigram realistic token frequencies for Phase 0 audit
        corpus = {lang: lines * 40 for lang, lines in SEED_CORPUS_BY_LANG.items()}
    else:
        raise SystemExit("Pass either --manifest <jsonl...> or --use-seed-corpus.")

    build_report = build_sa_tokenizer(corpus, args.output_dir, config=cfg)
    sp = load_sa_tokenizer(build_report["model_path"])
    audit_report = audit_tokenizer(sp, SEED_CORPUS_BY_LANG)

    full_report = {"build": build_report, "audit": audit_report}
    report_path = args.output_dir / "tokenizer_audit_report.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(full_report, indent=2, ensure_ascii=False))

    assert audit_report["naq_20_efflux_atomic"], f"naq efflux failure: {audit_report['naq_failures']}"
    assert audit_report["nguni_18_clusters_mergeable"], (
        f"Nguni mergeable failure: {audit_report['nguni_failures']}"
    )
    assert audit_report["unk_tokens"] == 0, f"Non-zero OOV: {audit_report['unk_by_lang']}"


if __name__ == "__main__":
    main()
