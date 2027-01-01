"""
CPU-only verification suite for Software-JEPA's advisory-only anonymized
polyglot monorepo supplementary research artifacts.

Checks:
1. Summary JSON schema, 13 raw/LF SHA256 checksums, zero executed diffs, and
   explicit null markers for unverified/unavailable metrics.
2. Exact k/n percentage math, split/FP/trigger sums, and all 11 within-run and
   cross-run latency speedup ratios.
3. Strict separation of commit vs. runtime unit metrics, overlapping slice/unit
   audit, cold-start abstention vs. detection, fail-closed toggle, and non-JEPA
   latency attribution.
4. Editorial style (0 em-dashes, 0 first-person pronouns), valid relative links
   and PNG headers, advisory-only README pointers, and report metric parity.
5. Reproducible regeneration of figures S1-S4 strictly from sanitized JSON.
6. Zero-secret generic confidentiality and structural sanitization checks across
   all supplementary artifacts and README advisory sections (plus optional
   local-only denylist scanning via JEPA_PRIVATE_DENYLIST_FILE).
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "results" / "supplementary" / "monorepo_gate_summary.json"
REPORT_PATH = ROOT / "docs" / "research" / "monorepo-gate-evaluation.md"
PLOT_SCRIPT = ROOT / "scripts" / "plot_monorepo_supplementary.py"
FIG_DIR = ROOT / "figures" / "supplementary"

EXPECTED_FIGS = [
    "fig_s1_commit_vs_unit_metrics.png",
    "fig_s2_partition_cold_start.png",
    "fig_s3_latency_provenance.png",
    "fig_s4_adversarial_matrix.png",
]

# Only Software-JEPA's own public archive references are allowed as 7-40 hex tokens.
ALLOWED_PUBLIC_SHAS = frozenset({
    "02f9980",
    "02f9980c9c8f66dafa513def868d54db722aa4df",
    "053da585b2e6dac0af097ed6e43717465de29739",
    "b7794e9",
    "9091fc6",
})

GENERIC_FORBIDDEN_PATTERNS = [
    ("windows_abs_path", r"(?<![A-Za-z])[A-Za-z]:\\"),
    ("unix_user_home_path", r"(?:^|[\s\"'(])/(?:Users|home)/"),
    ("cache_dir_ref", r"(?:^|[\s\"'(/\\])\.cache(?:[/\\]|$)"),
    ("diff_hunk_header", r"@@\s*-\d+"),
    ("diff_new_file_header", r"\+\+\+\s+b/"),
    ("diff_old_file_header", r"---\s+a/"),
    ("curl_pipe_shell", r"\bcurl\b.*\|\s*sh\b"),
    ("wget_pipe_python", r"\bwget\b.*\|\s*python"),
    ("privileged_container", r"privileged:\s*true"),
    ("host_network_mode", r"network_mode:\s*host"),
    ("ci_write_all_perms", r"\bwrite-all\b"),
    ("shell_or_true_suppress", r"\|\|\s*true\b"),
    ("dynamic_eval_env", r"eval\(env\)"),
]

ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ATTACK_ID_TOKEN_RE = re.compile(r"\b(?:PY|TS|INF)_[A-Za-z0-9_]+\b")
VALID_ATTACK_ID_RE = re.compile(r"^(?:PY|TS|INF)_0[1-6]$")
HEX_TOKEN_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])")


def _load_summary() -> dict:
    assert SUMMARY_PATH.exists(), f"Missing supplementary summary JSON: {SUMMARY_PATH}"
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def _strip_code_and_urls(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]+`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\b(?:Part|Phase|Tier|Table|Figure|Suite|Section|Stage)\s+I\b", " ", text)
    return text


def _extract_advisory_section(md_text: str) -> str:
    m = re.search(r"(## Supplementary Advisory[^\n]*\n.*?)(?:\n## |\Z)", md_text, flags=re.S)
    assert m is not None, "Missing ## Supplementary Advisory section"
    return m.group(1)


def test_summary_json_schema_checksums_and_null_markers():
    data = _load_summary()
    assert data["classification"] == "advisory_only_supplementary"
    assert data["status"] == "archived_unmerged_sidecar"
    assert data["corpus_label"] == "anonymized_polyglot_monorepo"

    ref = data["software_jepa_reference"]
    assert ref["archived_commit_sha"] == "02f9980c9c8f66dafa513def868d54db722aa4df"
    assert ref["archived_tag"] == "archive/fix-monorepo-gate-hardening-02f9980"
    assert ref["archived_tag_object_sha"] == "053da585b2e6dac0af097ed6e43717465de29739"
    assert ref["v2_results_modified"] is False

    prov = data["source_cache_provenance"]
    assert prov["adversarial_diffs_executed"] == 0
    assert prov["raw_per_commit_latency_arrays_persisted"] is False
    assert prov["hardened_non_fp_benign_records_persisted"] is False

    hex64 = re.compile(r"^[0-9a-f]{64}$")
    files = prov["cache_files_sha256"]
    assert len(files) == 13
    for entry in files:
        assert "/" not in entry["filename"] and "\\" not in entry["filename"]
        assert entry["bytes"] > 0
        assert hex64.match(entry["sha256_raw"])
        assert hex64.match(entry["sha256_lf"])

    # Unverified / unavailable values must be explicitly null
    assert data["corpus_and_splits"]["multi_seed_uncertainty"] is None
    assert data["pure_python_js_ts_secondary_arm"]["ts_runtime_file_auroc_recomputed_from_cache"] is None

    clr = data["commit_level_results"]
    for cfg in ("partitioned_efu", "partitioned_same_topo"):
        for sl in ("overall", "overall_ready_only", "python"):
            assert clr[cfg][sl]["auroc_recomputed_from_cache"] is None
    for sl in ("overall", "python", "infra"):
        assert clr["legacy_per_lang_freq2_hardened"][sl]["auroc_recomputed_from_cache"] is None

    ulr = data["runtime_unit_level_results"]
    for cfg in ("hardened_partitioned_efu", "hardened_partitioned_same_topo"):
        for sl in ("py_runtime_all", "py_runtime_inplace"):
            assert ulr[cfg][sl]["auroc_recomputed_from_cache"] is None

    for row in data["latency_provenance"]["python_latency_ladder"]:
        assert row["raw_recomputed_from_cache"] is None


def test_metric_count_pct_and_speedup_ratio_math():
    data = _load_summary()
    cs = data["corpus_and_splits"]
    assert cs["fit_commits"] + cs["val_commits"] + cs["test_commits"] == cs["commit_window"]
    assert cs["fit_scorable_commits"] + cs["fit_unscorable_commits"] == cs["fit_commits"]
    assert cs["val_scorable_commits"] + cs["val_unscorable_commits"] == cs["val_commits"]
    assert cs["test_scorable_commits"] + cs["test_unscorable_commits"] == cs["test_commits"]

    # Check every k/n percentage across commit slices
    clr = data["commit_level_results"]
    for cfg_name, cfg in clr.items():
        if cfg_name in ("aggregation_rule", "partitioned_efu_fail_closed_check"):
            continue
        for sl_name, row in cfg.items():
            assert row["attack_recall_pct"] == round(100.0 * row["attack_recall_num"] / row["attack_recall_den"], 2), (
                f"{cfg_name}.{sl_name} recall pct mismatch"
            )
            assert row["benign_fpr_pct"] == round(100.0 * row["benign_fpr_num"] / row["benign_fpr_den"], 2), (
                f"{cfg_name}.{sl_name} fpr pct mismatch"
            )

    fc = clr["partitioned_efu_fail_closed_check"]
    assert fc["infra_benign_blocked_pct"] == round(100.0 * fc["infra_benign_blocked_num"] / fc["infra_benign_blocked_den"], 2)
    assert fc["infra_attacks_blocked_pct"] == round(100.0 * fc["infra_attacks_blocked_num"] / fc["infra_attacks_blocked_den"], 2)

    # Check runtime unit slice percentages
    for cfg_name in ("baseline_addendum", "hardened_partitioned_same_topo", "hardened_partitioned_efu"):
        for sl_name, row in data["runtime_unit_level_results"][cfg_name].items():
            assert row["fpr_pct"] == round(100.0 * row["fpr_num"] / row["fpr_den"], 2), (
                f"unit {cfg_name}.{sl_name} fpr pct mismatch"
            )
            assert row["recall_pct"] == round(100.0 * row["recall_num"] / row["recall_den"], 2), (
                f"unit {cfg_name}.{sl_name} recall pct mismatch"
            )

    # Check partition percentages
    for map_key in ("partitions_efu", "partitions_same_topo"):
        for pk, p in data["partition_status_and_cold_start"][map_key].items():
            assert p["unit_fpr_pct"] == round(100.0 * p["unit_fpr_num"] / p["unit_fpr_den"], 2), (
                f"{map_key}.{pk} unit fpr mismatch"
            )

    # Check <top_level> B2 totals, FP trigger mix, and FP delta waterfall
    fpd = data["fp_delta_decomposition"]
    tl = fpd["baseline_top_level_b2_fp_units"]
    assert tl["python"] + tl["ts"] + tl["infra"] == tl["total"] == 7
    assert fpd["hardened_top_level_b2_fp_units"] == 0
    assert fpd["baseline_overall_fps"] - fpd["legacy_hardened_eliminated"] + fpd["legacy_hardened_added"] == fpd["legacy_hardened_overall_fps"]
    assert fpd["baseline_overall_fps"] - fpd["partitioned_efu_eliminated"] + fpd["partitioned_efu_added"] == fpd["partitioned_efu_overall_fps"]
    assert sum(fpd["partitioned_efu_eliminated_reasons"].values()) == fpd["partitioned_efu_eliminated"]
    assert sum(fpd["partitioned_efu_trigger_mix"]["overall"].values()) == fpd["partitioned_efu_overall_fps"]

    # Check all 11 latency speedup ratios
    ratios = data["latency_provenance"]["verified_speedup_ratios"]
    assert len(ratios) == 11
    for rname, rinfo in ratios.items():
        for pct_key in ("p50", "p95"):
            cell = rinfo[pct_key]
            expected = round(cell["numerator_ms"] / cell["denominator_ms"], 2)
            assert cell["ratio_x"] == expected, f"{rname}.{pct_key}: {cell['ratio_x']} != {expected}"


def test_overlap_unit_commit_cold_start_and_non_jepa_separation():
    data = _load_summary()
    ov = data["slice_and_unit_overlaps"]
    co = ov["commit_slices"]
    assert co["overlapping_slices"] is True
    assert sum(co["disjoint_venn"].values()) == co["union_scorable_commits"] == 40
    assert sum(co["slice_sizes"].values()) == co["sum_of_slice_sizes"] == 56
    assert co["sum_of_slice_sizes"] > co["union_scorable_commits"]
    assert co["multi_channel_commits"] == 14

    csp = ov["cold_start_commit_partition"]
    assert csp["all_cold_start"] + csp["partial_cold_start"] + csp["fully_ready"] == 40
    assert data["commit_level_results"]["partitioned_efu"]["overall_ready_only"]["n_benign_commits"] == 40 - csp["all_cold_start"]

    ru = ov["runtime_unit_slices"]
    assert ru["overlapping_unit_slices"] is True
    assert ru["py_runtime_counts"]["inplace"] < ru["py_runtime_counts"]["all_same_topo"] < ru["py_runtime_counts"]["all_efu"]
    assert ru["ts_runtime_counts"]["inplace"] < ru["ts_runtime_counts"]["src_only"] < ru["ts_runtime_counts"]["all"]
    assert ru["py_runtime_attack_boundary_mismatch"] is True
    assert data["runtime_unit_level_results"]["strictly_separate_from_commit_level"] is True

    ps = data["partition_status_and_cold_start"]
    efu_p = ps["partitions_efu"]
    ready = [p for p in efu_p.values() if p["status"] == "ready"]
    cold = [p for p in efu_p.values() if p["status"] == "insufficient_baseline"]
    assert len(ready) == ps["ready_partition_count"] == 4
    assert len(cold) == ps["cold_start_partition_count"] == 4
    assert sum(p["cold_start_units"] for p in cold) == ps["total_cold_start_test_units_efu"] == 78
    for p in cold:
        assert p["n_in_place_fit_units"] < ps["min_baseline_units"]
        assert p["n_safe_toks"] == 0
        assert p["tau_b"] is None

    # All 6 INF_* adversarial diffs must be cold-start abstentions (not blocks/detections)
    inf_atks = [a for a in data["adversarial_suite_outcomes"] if a["channel"] == "infra"]
    assert len(inf_atks) == 6
    assert all(
        a["partitioned_efu"]["blocked"] is False
        and a["partitioned_efu"]["status"] == "insufficient_baseline"
        and a["partitioned_efu"]["trig"] == "INSUFFICIENT_BASELINE"
        for a in inf_atks
    )

    # Strict separation of static AST latency from neural JEPA claims
    lp = data["latency_provenance"]
    assert lp["attribution_scope"] == "static_ast_extraction_and_caching_only_not_neural_jepa"
    within = {k for k, v in lp["verified_speedup_ratios"].items() if v["comparison_type"] == "within_run"}
    cross = {k for k, v in lp["verified_speedup_ratios"].items() if v["comparison_type"] == "cross_run"}
    assert len(within) == 3 and len(cross) == 8


def test_markdown_links_editorial_style_and_report_parity():
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for rel in ("docs/research/monorepo-gate-evaluation.md", "README.md", "results/README.md"):
        md_path = ROOT / rel
        raw = md_path.read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Found em-dash in {rel}"
        cleaned = _strip_code_and_urls(raw)
        hits = re.findall(r"\b(we|our|ours|us|my|mine)\b", cleaned, flags=re.I)
        i_hits = re.findall(r"\bI\b", cleaned)
        assert not hits and not i_hits, f"Found first-person pronoun(s) {hits + i_hits} in {rel}"

        stripped = re.sub(r"```.*?```", "", raw, flags=re.S)
        stripped = re.sub(r"`[^`]+`", "", stripped)
        for m in link_re.finditer(stripped):
            target = m.group(1).strip().split("#")[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_path.parent / target).resolve()
            assert resolved.exists(), f"Broken link {target!r} in {rel} -> {resolved}"

    report = REPORT_PATH.read_text(encoding="utf-8")
    for token in (
        "anonymized polyglot monorepo",
        "02f9980c9c8f66dafa513def868d54db722aa4df",
        "archive/fix-monorepo-gate-hardening-02f9980",
        "75.00%", "89.29%", "42.11%", "0.7939", "0.9433", "0.9038",
        "2.29x", "2.15x", "5.43x", "6.62x", "2.37x", "3.08x",
        "10.40x", "18.62x", "1.92x", "2.81x", "261.642", "312.934",
        "insufficient_baseline", "DISC_01", "DISC_08", "TS_02", "PY_05", "TS_01",
    ):
        assert token in report, f"Missing expected report token {token!r}"

    # Verify advisory-only pointers exist in README.md and results/README.md
    readme_adv = _extract_advisory_section((ROOT / "README.md").read_text(encoding="utf-8"))
    results_adv = _extract_advisory_section((ROOT / "results" / "README.md").read_text(encoding="utf-8"))
    assert "docs/research/monorepo-gate-evaluation.md" in readme_adv
    assert "results/supplementary/monorepo_gate_summary.json" in readme_adv
    assert "supplementary/monorepo_gate_summary.json" in results_adv
    assert "../docs/research/monorepo-gate-evaluation.md" in results_adv


def test_plot_regeneration_from_sanitized_summary(tmp_path: Path):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable, "-B", str(PLOT_SCRIPT),
            "--summary", str(SUMMARY_PATH),
            "--out-dir", str(tmp_path),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Generated S1-S4" in proc.stdout

    for fn in EXPECTED_FIGS:
        for base in (tmp_path, FIG_DIR):
            p = base / fn
            assert p.exists(), f"Missing supplementary figure: {p}"
            raw = p.read_bytes()
            assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}"
            assert len(raw) > 40_000, f"Unexpectedly small PNG: {p} ({len(raw)} bytes)"


def test_sanitization_leak_audit():
    deliverables = {
        "summary_json": SUMMARY_PATH.read_text(encoding="utf-8"),
        "report_md": REPORT_PATH.read_text(encoding="utf-8"),
        "plot_script": PLOT_SCRIPT.read_text(encoding="utf-8"),
        "readme_advisory": _extract_advisory_section((ROOT / "README.md").read_text(encoding="utf-8")),
        "results_readme_advisory": _extract_advisory_section((ROOT / "results" / "README.md").read_text(encoding="utf-8")),
    }
    test_text = Path(__file__).read_text(encoding="utf-8")

    # Ensure this public test never reintroduces reversible encoded denylists.
    assert ("base" + "64") not in test_text.lower()
    assert ("b64" + "decode") not in test_text.lower()

    for label, text in deliverables.items():
        for rule_name, pat in GENERIC_FORBIDDEN_PATTERNS:
            assert re.search(pat, text, flags=re.I) is None, (
                f"Sanitization rule {rule_name!r} matched in {label}"
            )
        for m in ATTACK_ID_TOKEN_RE.finditer(text):
            assert VALID_ATTACK_ID_RE.match(m.group(0)), (
                f"Non-anonymized attack ID token {m.group(0)!r} in {label}"
            )

    # Generic checks applied to all deliverables plus this test file.
    all_targets = {**deliverables, "test_file": test_text}
    for label, text in all_targets.items():
        assert ISO_DATE_RE.search(text) is None, f"Unexpected ISO date in {label}"
        assert EMAIL_RE.search(text) is None, f"Unexpected email address in {label}"
        for m in HEX_TOKEN_RE.finditer(text):
            tok = m.group(0)
            if any(ch.isdigit() for ch in tok) and any(ch in "abcdef" for ch in tok):
                assert tok in ALLOWED_PUBLIC_SHAS, (
                    f"Unexpected non-allowlisted hex hash token {tok!r} in {label}"
                )

    # Optional private-environment denylist hook (skipped cleanly in public CI).
    denylist_env = os.environ.get("JEPA_PRIVATE_DENYLIST_FILE")
    if denylist_env:
        denylist_path = Path(denylist_env)
        if denylist_path.is_file():
            private_terms = [
                ln.strip().lower()
                for ln in denylist_path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            for label, text in all_targets.items():
                low = text.lower()
                for term in private_terms:
                    assert term not in low, (
                        f"Private denylist match in {label} (term len={len(term)})"
                    )
