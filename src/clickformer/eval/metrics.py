"""Evaluation metrics for ClickFormer-Mini: WER, CER, Click-CER, CS, Hotword Recall, Empty-Noise FPR, & RTFx.

Preserves 100% compatibility with `click-asr-omni-300m` (`v1.1`) metrics while adding:
1. **Click-Cluster CER & Click-Place CER** across all 7 click languages (`zul`, `xho`, `ssw`,
   `nbl`, `nde`, `sot`, `naq`) plus recall, precision, and top confusion pairs.
2. **Code-Switching Breakdown** (`AfriSwitch` `[[EN]]...[[/EN]]` switch-span token recall +
   Code-Mixing Index `CMI` buckets).
3. **Entity / Hotword Recall** measuring zero-retrain `PrefixTrieBooster` / dual-head CTC lift
   on SA proper nouns, townships, clinics, and banking terms.
4. **Empty-Noise False-Positive Rate (FPR)** on dead-air / line-static / mic-pop clips (`ref == ""`)
   to verify Module 1 never hallucinates clicks on non-speech.
5. **`PazaBench` `RTFx`** (inverse real-time factor `audio_sec / compute_sec`) alongside `RTF`.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import jiwer

from clickformer import TARGET_LANGUAGES, canonicalize_lang
from clickformer.data.normalize import NormalizationConfig, normalize_text

# Longest-first click-cluster regexes per language family
_NGUNI_CLICK_CLUSTER_RE = re.compile(
    r"ngch|ngqh|ngxh|nkc|nkq|nkx|ngc|ngq|ngx|nch|nqh|nxh|"
    r"ch|gc|nc|kc|qh|gq|nq|kq|xh|gx|nx|kx|[cqx]"
)
_NGUNI_CLICK_PLACE_RE = re.compile(r"[cqx]")

_SOTHO_CLICK_CLUSTER_RE = re.compile(r"ngqh|ngq|nqh|qh|nq|q")
_SOTHO_CLICK_PLACE_RE = re.compile(r"q")

_KHOEKHOE_CLICK_CLUSTER_RE = re.compile(r"[\u01c0\u01c1\u01c2\u01c3](?:kh|[ghn])?")
_KHOEKHOE_CLICK_PLACE_RE = re.compile(r"[\u01c0\u01c1\u01c2\u01c3]")

_AFRISWITCH_EN_SPAN_RE = re.compile(r"\[\[EN\]\](.*?)\[\[/EN\]\]", flags=re.IGNORECASE)

CLICK_LANGUAGES: frozenset[str] = frozenset(
    lang for lang, meta in TARGET_LANGUAGES.items() if meta["click"]
)


@dataclass(frozen=True)
class EditStats:
    """Sequence-level Levenshtein alignment counts."""

    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_len: int
    hyp_len: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float | None:
        if self.ref_len == 0:
            return 0.0 if self.hyp_len == 0 else None
        return self.errors / self.ref_len

    @property
    def recall(self) -> float | None:
        if self.ref_len == 0:
            return None
        return self.hits / self.ref_len

    @property
    def precision(self) -> float | None:
        if self.hyp_len == 0:
            return None
        return self.hits / self.hyp_len


def _align_sequences(
    ref: Sequence[str],
    hyp: Sequence[str],
) -> tuple[EditStats, list[tuple[str, str]]]:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 2

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            cost_sub = dp[i - 1][j - 1] + (0 if r_tok == hyp[j - 1] else 1)
            cost_del = dp[i - 1][j] + 1
            cost_ins = dp[i][j - 1] + 1
            best, op = cost_sub, 0
            if cost_del < best:
                best, op = cost_del, 1
            if cost_ins < best:
                best, op = cost_ins, 2
            dp[i][j] = best
            bt[i][j] = op

    subs = dels = ins = hits = 0
    confusions: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if i > 0 and j > 0 and op == 0:
            if ref[i - 1] == hyp[j - 1]:
                hits += 1
            else:
                subs += 1
                confusions.append((ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or op == 1):
            dels += 1
            confusions.append((ref[i - 1], "<DEL>"))
            i -= 1
        else:
            ins += 1
            confusions.append(("<INS>", hyp[j - 1]))
            j -= 1

    confusions.reverse()
    return (
        EditStats(
            substitutions=subs,
            deletions=dels,
            insertions=ins,
            hits=hits,
            ref_len=n,
            hyp_len=m,
        ),
        confusions,
    )


def extract_click_tokens(text: str, lang: str, *, mode: str = "cluster") -> list[str]:
    """Extract ordered click graphemes/clusters from a normalized utterance."""
    iso = canonicalize_lang(lang)
    if iso not in CLICK_LANGUAGES:
        return []

    lowered = text.lower()
    if iso == "naq":
        pattern = _KHOEKHOE_CLICK_CLUSTER_RE if mode == "cluster" else _KHOEKHOE_CLICK_PLACE_RE
    elif iso == "sot":
        pattern = _SOTHO_CLICK_CLUSTER_RE if mode == "cluster" else _SOTHO_CLICK_PLACE_RE
    else:
        pattern = _NGUNI_CLICK_CLUSTER_RE if mode == "cluster" else _NGUNI_CLICK_PLACE_RE
    return pattern.findall(lowered)


def compute_wer_cer(references: Sequence[str], hypotheses: Sequence[str]) -> dict[str, float]:
    """Compute corpus-level WER and CER safely (filtering empty-reference noise pairs)."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(hypotheses)} hypotheses."
        )

    valid_pairs = [
        (r.strip(), h.strip()) for r, h in zip(references, hypotheses, strict=True) if r.strip()
    ]
    if not valid_pairs:
        return {"wer": 0.0, "cer": 0.0, "num_utterances": 0}

    refs, hyps = zip(*valid_pairs, strict=True)
    return {
        "wer": round(float(jiwer.wer(list(refs), list(hyps))), 6),
        "cer": round(float(jiwer.cer(list(refs), list(hyps))), 6),
        "num_utterances": len(valid_pairs),
    }


def compute_click_metrics(
    references: Sequence[str],
    hypotheses: Sequence[str],
    lang: str,
    *,
    top_k_confusions: int = 10,
) -> dict[str, object]:
    """Compute Click-Cluster CER, Click-Place CER, Click Recall/Precision & top confusions."""
    iso = canonicalize_lang(lang)
    if iso not in CLICK_LANGUAGES:
        return {
            "is_click_language": False,
            "click_cluster_cer": None,
            "click_place_cer": None,
            "click_recall": None,
            "click_precision": None,
            "ref_clicks": 0,
            "hyp_clicks": 0,
            "top_confusions": [],
        }

    c_subs = c_dels = c_ins = c_hits = c_ref = c_hyp = 0
    p_subs = p_dels = p_ins = p_hits = p_ref = p_hyp = 0
    confusion_counter: Counter[tuple[str, str]] = Counter()

    for ref, hyp in zip(references, hypotheses, strict=True):
        c_stats, c_confs = _align_sequences(
            extract_click_tokens(ref, iso, mode="cluster"),
            extract_click_tokens(hyp, iso, mode="cluster"),
        )
        c_subs += c_stats.substitutions
        c_dels += c_stats.deletions
        c_ins += c_stats.insertions
        c_hits += c_stats.hits
        c_ref += c_stats.ref_len
        c_hyp += c_stats.hyp_len
        confusion_counter.update(c_confs)

        p_stats, _ = _align_sequences(
            extract_click_tokens(ref, iso, mode="place"),
            extract_click_tokens(hyp, iso, mode="place"),
        )
        p_subs += p_stats.substitutions
        p_dels += p_stats.deletions
        p_ins += p_stats.insertions
        p_hits += p_stats.hits
        p_ref += p_stats.ref_len
        p_hyp += p_stats.hyp_len

    c_total = EditStats(c_subs, c_dels, c_ins, c_hits, c_ref, c_hyp)
    p_total = EditStats(p_subs, p_dels, p_ins, p_hits, p_ref, p_hyp)

    return {
        "is_click_language": True,
        "click_cluster_cer": round(c_total.error_rate, 6) if c_total.error_rate is not None else None,
        "click_place_cer": round(p_total.error_rate, 6) if p_total.error_rate is not None else None,
        "click_recall": round(c_total.recall, 6) if c_total.recall is not None else None,
        "click_precision": round(c_total.precision, 6) if c_total.precision is not None else None,
        "ref_clicks": c_ref,
        "hyp_clicks": c_hyp,
        "click_errors": {"substitutions": c_subs, "deletions": c_dels, "insertions": c_ins},
        "top_confusions": [
            {"ref": r, "hyp": h, "count": cnt}
            for (r, h), cnt in confusion_counter.most_common(top_k_confusions)
        ],
    }


def compute_empty_noise_fpr(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> dict[str, object]:
    """Measure hallucination false-positive rate on empty-target dead-air / line-static clips."""
    empty_hyps = [
        h.strip() for r, h in zip(references, hypotheses, strict=True) if not r.strip()
    ]
    if not empty_hyps:
        return {"num_empty_clips": 0, "false_positive_rate": 0.0, "hallucinated_chars": 0}

    fp_count = sum(1 for h in empty_hyps if len(h) > 0)
    halluc_chars = sum(len(h) for h in empty_hyps)
    return {
        "num_empty_clips": len(empty_hyps),
        "false_positives": fp_count,
        "false_positive_rate": round(fp_count / float(len(empty_hyps)), 6),
        "hallucinated_chars": halluc_chars,
    }


def compute_entity_hotword_recall(
    references: Sequence[str],
    hypotheses: Sequence[str],
    entities: Sequence[str],
    *,
    norm_config: NormalizationConfig | None = None,
) -> dict[str, object]:
    """Compute exact phrase recall/precision/F1 on SA proper nouns / hotwords (e.g. `PrefixTrieBooster`)."""
    cfg = norm_config or NormalizationConfig()
    norm_entities = sorted({normalize_text(e, config=cfg) for e in entities if normalize_text(e, config=cfg)})
    if not norm_entities:
        return {"num_entities": 0, "ref_mentions": 0, "hyp_mentions": 0, "recall": None, "precision": None, "f1": None}

    tp = ref_total = hyp_total = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        r_norm = f" {normalize_text(ref, config=cfg)} "
        h_norm = f" {normalize_text(hyp, config=cfg)} "
        for ent in norm_entities:
            # Match either standalone word/phrase or agglutinative suffix (`e-khayelitsha` -> `khayelitsha`)
            r_cnt = r_norm.count(ent)
            h_cnt = h_norm.count(ent)
            ref_total += r_cnt
            hyp_total += h_cnt
            tp += min(r_cnt, h_cnt)

    recall = (tp / float(ref_total)) if ref_total > 0 else None
    precision = (tp / float(hyp_total)) if hyp_total > 0 else None
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )
    return {
        "num_entities": len(norm_entities),
        "ref_mentions": ref_total,
        "hyp_mentions": hyp_total,
        "true_positives": tp,
        "recall": round(recall, 6) if recall is not None else None,
        "precision": round(precision, 6) if precision is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
    }


def compute_code_switching_metrics(
    references: Sequence[str],
    hypotheses: Sequence[str],
    *,
    tagged_references: Sequence[str] | None = None,
    cmis: Sequence[float] | None = None,
    norm_config: NormalizationConfig | None = None,
) -> dict[str, object]:
    """Compute AfriSwitch-style CS metrics: `[[EN]]...[[/EN]]` switch-span recall & CMI buckets."""
    cfg = norm_config or NormalizationConfig()
    result: dict[str, object] = {}

    if tagged_references is not None:
        span_ref_tokens = 0
        span_hits = 0
        for tagged_ref, hyp in zip(tagged_references, hypotheses, strict=True):
            hyp_tokens = Counter(normalize_text(hyp, config=cfg).split())
            for match in _AFRISWITCH_EN_SPAN_RE.findall(tagged_ref):
                en_words = normalize_text(match, config=cfg).split()
                for w in en_words:
                    span_ref_tokens += 1
                    if hyp_tokens[w] > 0:
                        span_hits += 1
                        hyp_tokens[w] -= 1
        result["switch_span_tokens"] = span_ref_tokens
        result["switch_span_recall"] = (
            round(span_hits / float(span_ref_tokens), 6) if span_ref_tokens > 0 else None
        )

    if cmis is not None:
        buckets: dict[str, tuple[list[str], list[str]]] = {
            "monolingual_0": ([], []),
            "low_cmi_0_15": ([], []),
            "mid_cmi_15_30": ([], []),
            "high_cmi_30_plus": ([], []),
        }
        for ref, hyp, cmi in zip(references, hypotheses, cmis, strict=True):
            if cmi <= 0.0:
                key = "monolingual_0"
            elif cmi <= 15.0:
                key = "low_cmi_0_15"
            elif cmi <= 30.0:
                key = "mid_cmi_15_30"
            else:
                key = "high_cmi_30_plus"
            buckets[key][0].append(ref)
            buckets[key][1].append(hyp)

        result["cmi_buckets"] = {
            k: compute_wer_cer(rs, hs) for k, (rs, hs) in buckets.items() if rs
        }

    return result


def compute_rtfx(total_audio_sec: float, total_compute_sec: float) -> dict[str, float]:
    """Compute both `RTF` (`compute / audio`, lower=better) and `PazaBench RTFx` (`audio / compute`)."""
    if total_audio_sec <= 0.0 or total_compute_sec <= 0.0:
        return {"rtf": 0.0, "rtfx": 0.0, "audio_sec": round(total_audio_sec, 3), "compute_sec": round(total_compute_sec, 3)}
    return {
        "rtf": round(total_compute_sec / total_audio_sec, 5),
        "rtfx": round(total_audio_sec / total_compute_sec, 3),
        "audio_sec": round(total_audio_sec, 3),
        "compute_sec": round(total_compute_sec, 3),
    }


def evaluate_predictions(
    references: Sequence[str],
    hypotheses: Sequence[str],
    langs: Sequence[str],
    *,
    is_telephony: Sequence[bool] | None = None,
    tagged_references: Sequence[str] | None = None,
    cmis: Sequence[float] | None = None,
    entities: Sequence[str] | None = None,
    total_audio_sec: float | None = None,
    total_compute_sec: float | None = None,
    norm_config: NormalizationConfig | None = None,
) -> dict[str, object]:
    """Compute complete multilingual, click-consonant, telephony, CS, hotword, and speed summary."""
    n = len(references)
    if len(hypotheses) != n or len(langs) != n:
        raise ValueError("references, hypotheses, and langs must have identical lengths.")
    if is_telephony is not None and len(is_telephony) != n:
        raise ValueError("is_telephony must match length of references.")

    tel_flags = list(is_telephony) if is_telephony is not None else [False] * n
    cfg = norm_config or NormalizationConfig()

    norm_refs: list[str] = []
    norm_hyps: list[str] = []
    by_lang: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    clean_pairs: tuple[list[str], list[str]] = ([], [])
    tel_pairs: tuple[list[str], list[str]] = ([], [])

    for ref, hyp, lang, tel in zip(references, hypotheses, langs, tel_flags, strict=True):
        iso = canonicalize_lang(lang)
        n_ref = normalize_text(ref, lang=iso, config=cfg)
        n_hyp = normalize_text(hyp, lang=iso, config=cfg)
        norm_refs.append(n_ref)
        norm_hyps.append(n_hyp)

        by_lang[iso][0].append(n_ref)
        by_lang[iso][1].append(n_hyp)
        if n_ref:
            if tel:
                tel_pairs[0].append(n_ref)
                tel_pairs[1].append(n_hyp)
            else:
                clean_pairs[0].append(n_ref)
                clean_pairs[1].append(n_hyp)

    overall = compute_wer_cer(norm_refs, norm_hyps)
    empty_noise = compute_empty_noise_fpr(norm_refs, norm_hyps)

    per_language: dict[str, dict[str, object]] = {}
    wers_for_macro: list[float] = []
    cers_for_macro: list[float] = []
    click_cers_for_macro: list[float] = []

    for iso in sorted(by_lang):
        l_refs, l_hyps = by_lang[iso]
        base = compute_wer_cer(l_refs, l_hyps)
        click = compute_click_metrics(l_refs, l_hyps, iso)
        per_language[iso] = {**base, **click}
        if base["num_utterances"] > 0:
            wers_for_macro.append(base["wer"])
            cers_for_macro.append(base["cer"])
        if isinstance(click["click_cluster_cer"], float):
            click_cers_for_macro.append(click["click_cluster_cer"])

    macro = {
        "macro_wer": round(sum(wers_for_macro) / len(wers_for_macro), 6) if wers_for_macro else 0.0,
        "macro_cer": round(sum(cers_for_macro) / len(cers_for_macro), 6) if cers_for_macro else 0.0,
        "macro_click_cluster_cer": (
            round(sum(click_cers_for_macro) / len(click_cers_for_macro), 6)
            if click_cers_for_macro
            else None
        ),
        "num_languages": len(per_language),
    }

    report: dict[str, object] = {
        "overall": overall,
        "macro": macro,
        "per_language": per_language,
    }
    if clean_pairs[0]:
        report["clean_16k"] = compute_wer_cer(clean_pairs[0], clean_pairs[1])
    if tel_pairs[0]:
        report["telephony_8k"] = compute_wer_cer(tel_pairs[0], tel_pairs[1])
    if int(empty_noise["num_empty_clips"]) > 0:  # type: ignore[arg-type]
        report["empty_noise"] = empty_noise
    if tagged_references is not None or cmis is not None:
        report["code_switching"] = compute_code_switching_metrics(
            norm_refs, norm_hyps, tagged_references=tagged_references, cmis=cmis, norm_config=cfg
        )
    if entities:
        report["entity_recall"] = compute_entity_hotword_recall(
            norm_refs, norm_hyps, entities, norm_config=cfg
        )
    if total_audio_sec is not None and total_compute_sec is not None:
        report["speed"] = compute_rtfx(total_audio_sec, total_compute_sec)

    return report


def format_eval_markdown(report: dict[str, object], *, title: str = "ClickFormer-Mini Evaluation") -> str:
    """Format an `evaluate_predictions` report dict into a clean GitHub Markdown summary."""
    lines = [
        f"## {title}",
        "",
        "| Language | Utterances | WER (%) | CER (%) | Click-Cluster CER (%) | Click-Place CER (%) | Click Recall (%) | Ref Clicks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    per_lang: dict[str, dict[str, object]] = report["per_language"]  # type: ignore[assignment]
    for iso in sorted(per_lang):
        row = per_lang[iso]
        name = TARGET_LANGUAGES.get(iso, {}).get("name", iso)
        c_cer = f"{float(row['click_cluster_cer']) * 100:.2f}" if row.get("click_cluster_cer") is not None else "—"
        p_cer = f"{float(row['click_place_cer']) * 100:.2f}" if row.get("click_place_cer") is not None else "—"
        c_rec = f"{float(row['click_recall']) * 100:.2f}" if row.get("click_recall") is not None else "—"
        lines.append(
            f"| `{iso}` ({name}) | {row['num_utterances']} | {float(row['wer']) * 100:.2f} | "
            f"{float(row['cer']) * 100:.2f} | {c_cer} | {p_cer} | {c_rec} | {int(row.get('ref_clicks', 0))} |"
        )

    macro: dict[str, object] = report["macro"]  # type: ignore[assignment]
    overall: dict[str, object] = report["overall"]  # type: ignore[assignment]
    m_click = (
        f"{float(macro['macro_click_cluster_cer']) * 100:.2f}"
        if macro.get("macro_click_cluster_cer") is not None
        else "—"
    )
    lines.append(
        f"| **Macro Average ({macro['num_languages']} langs)** | {overall['num_utterances']} | "
        f"**{float(macro['macro_wer']) * 100:.2f}** | **{float(macro['macro_cer']) * 100:.2f}** | "
        f"**{m_click}** | — | — | — |"
    )

    extras: list[str] = []
    if "telephony_8k" in report:
        tel: dict[str, object] = report["telephony_8k"]  # type: ignore[assignment]
        extras.append(
            f"- **8 kHz Telephony (`n={tel['num_utterances']}`):** WER `{float(tel['wer']) * 100:.2f}%` | CER `{float(tel['cer']) * 100:.2f}%`"
        )
    if "empty_noise" in report:
        en: dict[str, object] = report["empty_noise"]  # type: ignore[assignment]
        extras.append(
            f"- **Empty-Noise Hallucination FPR (`n={en['num_empty_clips']}`):** `{float(en['false_positive_rate']) * 100:.2f}%`"
        )
    if "code_switching" in report:
        cs: dict[str, object] = report["code_switching"]  # type: ignore[assignment]
        if cs.get("switch_span_recall") is not None:
            extras.append(
                f"- **Code-Switching `[[EN]]` Span Recall (`tokens={cs['switch_span_tokens']}`):** "
                f"`{float(cs['switch_span_recall']) * 100:.2f}%`"
            )
    if "entity_recall" in report:
        er: dict[str, object] = report["entity_recall"]  # type: ignore[assignment]
        if er.get("recall") is not None:
            extras.append(
                f"- **Hotword / Entity Recall (`mentions={er['ref_mentions']}`):** "
                f"`{float(er['recall']) * 100:.2f}%` (F1 `{float(er['f1'] or 0.0) * 100:.2f}%`)"
            )
    if "speed" in report:
        sp: dict[str, object] = report["speed"]  # type: ignore[assignment]
        extras.append(
            f"- **Speed (`PazaBench` metric):** RTF `{sp['rtf']}` | **RTFx `{sp['rtfx']}x`**"
        )

    if extras:
        lines.append("")
        lines.extend(extras)

    return "\n".join(lines) + "\n"
