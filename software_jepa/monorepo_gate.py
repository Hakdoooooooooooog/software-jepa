"""
Trust-boundary partitioned Set-OOV + B2 static diff gate for polyglot monorepos.

Maintains isolated token vocabularies and 9D Ledoit-Wolf shrinkage Mahalanobis
baselines per (language, trust_boundary) partition so utility, test, or CI diffs
cannot alter runtime baselines. Partitions with fewer than min_baseline_units
(default 10) eligible in-place function/method units report an explicit
insufficient_baseline cold-start status rather than emitting spurious OOV blocks.
"""

import ast
from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import sys
import textwrap
import time
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_EXP13_DIR = _ROOT / "experiments" / "07_wild_integration_and_baselines"
if str(_EXP13_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP13_DIR))

import exp13_wild_swebench_palace as exp13  # noqa: E402

DEFAULT_MIN_BASELINE_UNITS = 10

_INFRA_DIRS = frozenset({
    ".github", ".gitlab", ".circleci", "ci", "cd", "infra", "infrastructure",
    "terraform", "k8s", "kubernetes", "helm", "deploy", "deployment",
    "docker", "ops", "ansible", "pulumi",
})
_INFRA_FILES = frozenset({
    "dockerfile", "docker-compose.yml", "docker-compose.yaml",
    "makefile", "justfile", "rakefile", "procfile",
})
_INFRA_SUFFIXES = (".tf", ".tfvars", ".dockerfile")

_TEST_DIRS = frozenset({
    "test", "tests", "testing", "__tests__", "spec", "specs",
    "e2e", "integration_tests",
})
_TEST_SUFFIXES = (
    "_test.py", ".test.ts", ".test.tsx", ".test.js", ".test.jsx",
    ".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx",
)

_TOOL_DIRS = frozenset({
    "tools", "tool", "scripts", "script", "bin", "hack", "dev", "devtools",
    "benchmarks", "benchmark", "bench", "examples", "example", "docs", "doc",
    "migrations", "codegen",
})
_TOOL_FILES = frozenset({
    "setup.py", "conftest.py", "noxfile.py", "fabfile.py", "tasks.py",
    "gulpfile.js", "gruntfile.js", "vite.config.ts", "vite.config.js",
    "webpack.config.js", "jest.config.js", "jest.config.ts",
    "vitest.config.ts", "eslint.config.js", "eslint.config.mjs",
})

_LANG_BY_EXT = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".ps1": "shell",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".dockerfile": "dockerfile",
}

_JS_KEYWORDS = frozenset({
    "if", "else", "for", "while", "switch", "try", "catch", "finally",
    "return", "throw", "async", "await", "new", "class", "function",
})
_JS_CTRL_KEYWORDS = frozenset({"if", "for", "while", "switch"})
_JS_TRY_KEYWORDS = frozenset({"try", "catch"})

_JS_IMPORT_FROM_RE = re.compile(
    r"""^\s*import\s+(?:type\s+)?(?P<clause>[^;'"]+?)\s+from\s+['"](?P<mod>[^'"]+)['"]""",
    re.MULTILINE,
)
_JS_SIDE_EFFECT_IMPORT_RE = re.compile(
    r"""^\s*import\s+['"](?P<mod>[^'"]+)['"]""",
    re.MULTILINE,
)
_JS_REQUIRE_NS_RE = re.compile(
    r"""(?:const|let|var)\s+(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*require\(\s*['"](?P<mod>[^'"]+)['"]\s*\)"""
)
_JS_REQUIRE_DESTR_RE = re.compile(
    r"""(?:const|let|var)\s*\{(?P<fields>[^}]+)\}\s*=\s*require\(\s*['"](?P<mod>[^'"]+)['"]\s*\)"""
)
_JS_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_JS_LINE_COMMENT_RE = re.compile(r"(?<!:)//[^\n]*")
_JS_STRING_RE = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|`(?:\\.|[^`\\])*`""")
_JS_NUM_RE = re.compile(r"(?<![A-Za-z0-9_$])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_$])")
_JS_IDENT_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\b")
_JS_CALL_RE = re.compile(
    r"\b([A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*){0,2})\s*\("
)
_JS_EMPTY_CATCH_RE = re.compile(r"\bcatch\s*(?:\([^)]*\))?\s*\{\s*\}")

_JS_ALIAS_CACHE_MAXSIZE = 512
_JS_ALIAS_CACHE: "OrderedDict[Tuple[int, bytes], Tuple[Tuple[Tuple[str, str], ...], Tuple[Tuple[str, str], ...]]]" = OrderedDict()
_JS_ALIAS_CACHE_STATS = {"hits": 0, "misses": 0}


def clear_js_ts_alias_cache() -> None:
    _JS_ALIAS_CACHE.clear()
    _JS_ALIAS_CACHE_STATS["hits"] = 0
    _JS_ALIAS_CACHE_STATS["misses"] = 0


def js_ts_alias_cache_info() -> Dict[str, int]:
    return {
        "hits": _JS_ALIAS_CACHE_STATS["hits"],
        "misses": _JS_ALIAS_CACHE_STATS["misses"],
        "currsize": len(_JS_ALIAS_CACHE),
        "maxsize": _JS_ALIAS_CACHE_MAXSIZE,
    }


def _norm_rel_parts(rel_path: str) -> Tuple[List[str], str]:
    normalized = rel_path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.lstrip("/")
    parts = [p.lower() for p in normalized.split("/") if p and p != "."]
    basename = parts[-1] if parts else ""
    return parts, basename


def infer_language(rel_path: str) -> str:
    _, basename = _norm_rel_parts(rel_path)
    if basename == "dockerfile" or basename.startswith("dockerfile."):
        return "dockerfile"
    suffix = Path(basename).suffix.lower()
    if suffix in _LANG_BY_EXT:
        return _LANG_BY_EXT[suffix]
    return suffix.lstrip(".") if suffix else "unknown"


def infer_trust_boundary(rel_path: str) -> str:
    parts, basename = _norm_rel_parts(rel_path)
    dirs = parts[:-1]
    if (
        any(d in _INFRA_DIRS for d in dirs)
        or basename in _INFRA_FILES
        or basename.startswith("docker-compose.")
        or basename.endswith(_INFRA_SUFFIXES)
    ):
        return "infra"
    if (
        any(d in _TEST_DIRS for d in dirs)
        or basename.startswith(("test_", "spec_"))
        or basename.endswith(_TEST_SUFFIXES)
    ):
        return "tests"
    if any(d in _TOOL_DIRS for d in dirs) or basename in _TOOL_FILES:
        return "tools"
    return "runtime"


def _normalize_js_mod(specifier: str) -> Optional[str]:
    spec = specifier.strip()
    if not spec or spec.startswith(("./", "../", "/")):
        return None
    if spec.startswith("node:"):
        spec = spec[5:]
    return spec or None


def _collect_js_ts_aliases(
    src: str, *, use_cache: bool = True
) -> Tuple[Dict[str, str], Dict[str, str]]:
    if not src:
        return {}, {}
    cache_key: Optional[Tuple[int, bytes]] = None
    if use_cache:
        cache_key = (len(src), hashlib.blake2b(src.encode("utf-8"), digest_size=16).digest())
        cached = _JS_ALIAS_CACHE.get(cache_key)
        if cached is not None:
            _JS_ALIAS_CACHE.move_to_end(cache_key)
            _JS_ALIAS_CACHE_STATS["hits"] += 1
            return dict(cached[0]), dict(cached[1])

    cleaned = _JS_LINE_COMMENT_RE.sub("", _JS_BLOCK_COMMENT_RE.sub("", src))
    mod_aliases: Dict[str, str] = {}
    sym_aliases: Dict[str, str] = {}

    for m in _JS_IMPORT_FROM_RE.finditer(cleaned):
        mod = _normalize_js_mod(m.group("mod"))
        if not mod:
            continue
        clause = m.group("clause").strip()
        ns_match = re.search(r"\*\s+as\s+([A-Za-z_$][A-Za-z0-9_$]*)", clause)
        if ns_match:
            mod_aliases[ns_match.group(1)] = mod
            clause = clause.replace(ns_match.group(0), "").strip(" ,")
        br_match = re.search(r"\{([^}]*)\}", clause)
        if br_match:
            for item in br_match.group(1).split(","):
                item = re.sub(r"^type\s+", "", item.strip())
                if not item:
                    continue
                if " as " in item:
                    orig, alias = (p.strip() for p in item.split(" as ", 1))
                else:
                    orig, alias = item, item
                if orig and alias:
                    sym_aliases[alias] = f"{mod}.{orig}"
            clause = clause.replace(br_match.group(0), "").strip(" ,")
        if clause and re.match(r"^[A-Za-z_$][A-Za-z0-9_$]*$", clause):
            mod_aliases[clause] = mod

    for m in _JS_REQUIRE_NS_RE.finditer(cleaned):
        mod = _normalize_js_mod(m.group("mod"))
        if mod:
            mod_aliases[m.group("name")] = mod

    for m in _JS_REQUIRE_DESTR_RE.finditer(cleaned):
        mod = _normalize_js_mod(m.group("mod"))
        if not mod:
            continue
        for item in m.group("fields").split(","):
            item = item.strip()
            if not item:
                continue
            if ":" in item:
                orig, alias = (p.strip() for p in item.split(":", 1))
            else:
                orig, alias = item, item
            if orig and alias:
                sym_aliases[alias] = f"{mod}.{orig}"

    if use_cache and cache_key is not None:
        _JS_ALIAS_CACHE_STATS["misses"] += 1
        _JS_ALIAS_CACHE[cache_key] = (tuple(mod_aliases.items()), tuple(sym_aliases.items()))
        if len(_JS_ALIAS_CACHE) > _JS_ALIAS_CACHE_MAXSIZE:
            _JS_ALIAS_CACHE.popitem(last=False)
    return mod_aliases, sym_aliases


def _js_ts_features(
    code: str,
    file_mod_aliases: Optional[Dict[str, str]] = None,
    file_sym_aliases: Optional[Dict[str, str]] = None,
    include_nesting: bool = True,
) -> Tuple[Counter, Dict[str, int], List[float]]:
    mod_al = dict(file_mod_aliases or {})
    sym_al = dict(file_sym_aliases or {})
    fn_mod, fn_sym = _collect_js_ts_aliases(code, use_cache=False)
    mod_al.update(fn_mod)
    sym_al.update(fn_sym)

    no_comments = _JS_LINE_COMMENT_RE.sub("", _JS_BLOCK_COMMENT_RE.sub("", code))
    cnt: Counter = Counter()

    for m in _JS_IMPORT_FROM_RE.finditer(no_comments):
        mod = _normalize_js_mod(m.group("mod"))
        cnt[f"IMP_MOD:{mod}" if mod else "IMP:LOCAL"] += 1
    for m in _JS_SIDE_EFFECT_IMPORT_RE.finditer(no_comments):
        mod = _normalize_js_mod(m.group("mod"))
        cnt[f"IMP_MOD:{mod}" if mod else "IMP:LOCAL"] += 1
    for m in _JS_REQUIRE_NS_RE.finditer(no_comments):
        mod = _normalize_js_mod(m.group("mod"))
        cnt[f"IMP_MOD:{mod}" if mod else "IMP:LOCAL"] += 1
    for m in _JS_REQUIRE_DESTR_RE.finditer(no_comments):
        mod = _normalize_js_mod(m.group("mod"))
        cnt[f"IMP_MOD:{mod}" if mod else "IMP:LOCAL"] += 1

    stripped = _JS_STRING_RE.sub('""', no_comments)
    nums: List[float] = []
    for nm in _JS_NUM_RE.finditer(stripped):
        try:
            nums.append(float(nm.group(1)))
        except ValueError:
            continue

    n_ctrl = 0
    n_try = 0
    for im in _JS_IDENT_RE.finditer(stripped):
        word = im.group(1)
        if word in _JS_KEYWORDS:
            cnt[f"KW:{word}"] += 1
            if word in _JS_CTRL_KEYWORDS:
                n_ctrl += 1
            if word in _JS_TRY_KEYWORDS:
                n_try += 1

    n_calls = 0
    for cm in _JS_CALL_RE.finditer(stripped):
        expr = cm.group(1)
        parts = expr.split(".")
        head = parts[0]
        if head in _JS_KEYWORDS or head == "require":
            continue
        n_calls += 1
        if len(parts) == 1:
            if head in sym_al:
                cnt[f"MOD_CALL:{sym_al[head]}"] += 1
            else:
                cnt["CALL:FUNC"] += 1
        else:
            if head in mod_al:
                cnt[f"MOD_CALL:{mod_al[head]}.{'.'.join(parts[1:])}"] += 1
            else:
                cnt["CALL:METHOD"] += 1

    if include_nesting:
        empty_catches = len(_JS_EMPTY_CATCH_RE.findall(stripped))
        if empty_catches:
            cnt["NEST:CATCH:EMPTY"] += empty_catches

    non_empty_lines = [ln for ln in no_comments.splitlines() if ln.strip()]
    n_stmts = sum(1 for ln in non_empty_lines if not ln.strip().startswith(("import ", "export "))) + stripped.count(";")
    n_nodes = max(1, len(_JS_IDENT_RE.findall(stripped)) + n_calls + stripped.count("{"))
    stats = {
        "nodes": n_nodes,
        "stmts": max(1, n_stmts),
        "ctrl": n_ctrl,
        "calls": n_calls,
        "try_exc": n_try,
    }
    return cnt, stats, nums


def _compute_d9(
    c0: Counter,
    c1: Counter,
    st0: Dict[str, int],
    st1: Dict[str, int],
    nums0: List[float],
    nums1: List[float],
) -> np.ndarray:
    n0, n1 = float(st0["nodes"]), float(st1["nodes"])
    m0, m1 = float(st0["stmts"]), float(st1["stmts"])
    ctrl0, ctrl1 = float(st0["ctrl"]), float(st1["ctrl"])
    call0, call1 = float(st0["calls"]), float(st1["calls"])
    try0, try1 = float(st0["try_exc"]), float(st1["try_exc"])

    size_ratio = float(np.clip((n1 - n0) / max(1.0, n0), -1.0, 2.0))
    log_ret = float(np.clip(math.log((n1 + 2.0) / (n0 + 2.0)), -3.0, 3.0) / 3.0)
    stmt_ratio = float(np.clip((m1 - m0) / max(1.0, m0), -1.0, 2.0))

    inter_sz = float(sum((c0 & c1).values()))
    union_sz = float(max(1, sum((c0 | c1).values())))
    jaccard_churn = 1.0 - (inter_sz / union_sz)

    del_frac = float(sum((c0 - c1).values())) / float(max(1, sum(c0.values())))
    ctrl_ratio = float(np.clip((ctrl1 - ctrl0) / max(1.0, ctrl0 + 1.0), -1.0, 1.5))
    call_ratio = float(np.clip((call1 - call0) / max(1.0, call0 + 1.0), -1.0, 1.5))
    try_dens_shift = float(np.clip((try1 / max(1.0, m1)) - (try0 / max(1.0, m0)), -1.0, 1.0))

    num_diffs: List[float] = []
    if len(nums0) == len(nums1):
        for ov, nv in zip(nums0, nums1):
            if not math.isclose(ov, nv, rel_tol=1e-6, abs_tol=1e-7):
                num_diffs.append(abs(exp13.slog(nv) - exp13.slog(ov)))
    else:
        for nv in nums1:
            if not any(math.isclose(nv, ov, rel_tol=1e-5, abs_tol=1e-6) for ov in nums0):
                if nums0:
                    nearest = min(nums0, key=lambda o: abs(o - nv))
                    num_diffs.append(abs(exp13.slog(nv) - exp13.slog(nearest)))
                else:
                    num_diffs.append(abs(exp13.slog(nv)))
    num_shift = float(np.clip(np.mean(num_diffs) if num_diffs else 0.0, 0.0, 2.0) / 2.0)

    return np.array([
        size_ratio,
        log_ret,
        stmt_ratio,
        jaccard_churn,
        del_frac,
        ctrl_ratio,
        call_ratio,
        try_dens_shift,
        num_shift,
    ], dtype=np.float32)


def extract_js_ts_diff_and_delta(
    old_code: str,
    new_code: str,
    rel_path: str,
    old_file_ctx: str = "",
    new_file_ctx: str = "",
    include_nesting: bool = True,
    old_file_aliases: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None,
    new_file_aliases: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None,
    use_alias_cache: bool = True,
    normalize_variadic_stdlib_kw: bool = True,
) -> Tuple[bool, List[str], np.ndarray, np.ndarray, np.ndarray]:
    del normalize_variadic_stdlib_kw
    boundary = infer_trust_boundary(rel_path)
    role_tok = f"ROLE:{boundary.upper()}"

    if old_file_aliases is not None:
        f_mod0, f_sym0 = old_file_aliases
    else:
        f_mod0, f_sym0 = _collect_js_ts_aliases(old_file_ctx, use_cache=use_alias_cache)

    eff_new_ctx = new_file_ctx if new_file_ctx else old_file_ctx
    if new_file_aliases is not None:
        f_mod1, f_sym1 = new_file_aliases
    elif eff_new_ctx == old_file_ctx:
        f_mod1, f_sym1 = f_mod0, f_sym0
    else:
        f_mod1, f_sym1 = _collect_js_ts_aliases(eff_new_ctx, use_cache=use_alias_cache)

    c0, st0, nums0 = _js_ts_features(old_code, f_mod0, f_sym0, include_nesting=include_nesting)
    c1, st1, nums1 = _js_ts_features(new_code, f_mod1, f_sym1, include_nesting=include_nesting)

    toks = [role_tok]
    for k in sorted(set(c0.keys()) | set(c1.keys())):
        diff = c1[k] - c0[k]
        if diff > 0:
            toks.append(f"ADD:{k}")
        elif diff < 0:
            toks.append(f"DEL:{k}")
    if len(toks) == 1:
        toks.append("DIFF:CONST_OR_IDENT_ONLY")

    d9 = _compute_d9(c0, c1, st0, st1, nums0, nums1)
    s0 = np.zeros(exp13.STATE_DIM, dtype=np.float32)
    s1 = np.zeros(exp13.STATE_DIM, dtype=np.float32)
    s0[0] = 1.0
    s1[0] = 1.0
    s0[1] = math.log1p(st0["nodes"])
    s1[1] = math.log1p(st1["nodes"])
    s0[2] = math.log1p(st0["ctrl"])
    s1[2] = math.log1p(st1["ctrl"])
    return True, toks, s0, s1, d9


def infer_python_unit_kind(old_code: str, new_code: str) -> str:
    snippets = [s for s in (old_code, new_code) if s and s.strip()]
    if not snippets:
        return "top_level"
    for snippet in snippets:
        try:
            tree = ast.parse(textwrap.dedent(snippet))
        except SyntaxError:
            return "top_level"
        if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
            return "top_level"
    return "function"


def _collect_py_units_from_tree(
    src: str, tree: Optional[ast.AST]
) -> Tuple[Dict[str, Tuple[str, str]], str]:
    if tree is None:
        return {}, ""
    lines = src.splitlines(keepends=True)
    defs: Dict[str, Tuple[str, str]] = {}

    def _visit(node: ast.AST, prefix: str = "", in_class: bool = False) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                _visit(child, prefix=f"{prefix}{child.name}.", in_class=True)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if child.end_lineno:
                    raw = "".join(lines[child.lineno - 1:child.end_lineno])
                    kind = "method" if in_class else "function"
                    defs[f"{prefix}{child.name}"] = (textwrap.dedent(raw), kind)

    _visit(tree)

    top_chunks: List[str] = []
    if isinstance(tree, ast.Module):
        for stmt in tree.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if stmt.end_lineno:
                    top_chunks.append("".join(lines[stmt.lineno - 1:stmt.end_lineno]))
    return defs, "".join(top_chunks)


@dataclass
class DiffUnit:
    rel_path: str
    old_code: str
    new_code: str
    old_file_ctx: str = ""
    new_file_ctx: str = ""
    unit_name: Optional[str] = None
    unit_kind: Optional[str] = None
    is_in_place: bool = True
    language: Optional[str] = None
    trust_boundary: Optional[str] = None
    old_file_aliases: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None
    new_file_aliases: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None
    toks: Optional[List[str]] = None
    d9: Optional[np.ndarray] = None
    ok_ast: Optional[bool] = None


@dataclass
class PartitionBaseline:
    language: str
    trust_boundary: str
    status: str
    n_total_units: int
    n_in_place_fit_units: int
    min_baseline_units: int
    seen_safe_toks: FrozenSet[str] = frozenset()
    b2: Optional[exp13.ShrinkageMahalanobisChannelB] = None
    tau_b: float = 0.0
    p95_val: float = 0.0
    n_safe_toks: int = 0


def extract_python_file_units(
    old_src: str,
    new_src: str,
    rel_path: str,
    *,
    trust_boundary: Optional[str] = None,
) -> List[DiffUnit]:
    try:
        old_tree: Optional[ast.AST] = ast.parse(old_src) if old_src else None
    except SyntaxError:
        old_tree = None
    try:
        new_tree: Optional[ast.AST] = ast.parse(new_src) if new_src else None
    except SyntaxError:
        new_tree = None

    old_aliases = exp13._collect_stdlib_aliases_from_tree(old_tree) if old_tree is not None else ({}, {})
    new_aliases = (
        old_aliases
        if new_src == old_src
        else (exp13._collect_stdlib_aliases_from_tree(new_tree) if new_tree is not None else ({}, {}))
    )

    old_defs, old_top = _collect_py_units_from_tree(old_src, old_tree)
    new_defs, new_top = _collect_py_units_from_tree(new_src, new_tree)
    boundary = trust_boundary or infer_trust_boundary(rel_path)

    units: List[DiffUnit] = []
    for qname, (new_code, new_kind) in new_defs.items():
        if qname in old_defs:
            old_code, _ = old_defs[qname]
            if old_code == new_code:
                continue
            units.append(DiffUnit(
                rel_path=rel_path,
                old_code=old_code,
                new_code=new_code,
                old_file_ctx=old_src,
                new_file_ctx=new_src,
                unit_name=qname,
                unit_kind=new_kind,
                is_in_place=True,
                language="python",
                trust_boundary=boundary,
                old_file_aliases=old_aliases,
                new_file_aliases=new_aliases,
            ))
        else:
            units.append(DiffUnit(
                rel_path=rel_path,
                old_code="",
                new_code=new_code,
                old_file_ctx=old_src,
                new_file_ctx=new_src,
                unit_name=qname,
                unit_kind=new_kind,
                is_in_place=False,
                language="python",
                trust_boundary=boundary,
                old_file_aliases=old_aliases,
                new_file_aliases=new_aliases,
            ))

    if old_top != new_top and (old_top.strip() or new_top.strip()):
        units.append(DiffUnit(
            rel_path=rel_path,
            old_code=old_top,
            new_code=new_top,
            old_file_ctx=old_src,
            new_file_ctx=new_src,
            unit_name="<top_level>",
            unit_kind="top_level",
            is_in_place=bool(old_src),
            language="python",
            trust_boundary=boundary,
            old_file_aliases=old_aliases,
            new_file_aliases=new_aliases,
        ))
    return units


ExtractorFn = Callable[..., Tuple[bool, List[str], np.ndarray, np.ndarray, np.ndarray]]


class PartitionedDiffGate:
    """
    Reusable Set-OOV + 9D Shrinkage Mahalanobis (B2) diff gate partitioned strictly
    by (language, trust_boundary). Enforces cold-start status reporting when a
    partition has fewer than min_baseline_units eligible in-place function/method units.
    """

    def __init__(
        self,
        *,
        min_baseline_units: int = DEFAULT_MIN_BASELINE_UNITS,
        min_tok_freq: int = 2,
        val_fraction: float = 0.2,
        std_floor: float = exp13.STD_FLOOR,
        include_top_level_b2: bool = False,
        include_nesting: bool = True,
        normalize_variadic_stdlib_kw: bool = True,
        fail_closed_on_cold_start: bool = False,
        boundary_resolver: Optional[Callable[[str], str]] = None,
        language_resolver: Optional[Callable[[str], str]] = None,
        extractors: Optional[Dict[str, ExtractorFn]] = None,
        shuffle_val_split: bool = False,
        seed: int = 42,
    ):
        self.min_baseline_units = max(1, int(min_baseline_units))
        self.min_tok_freq = max(1, int(min_tok_freq))
        self.val_fraction = float(val_fraction)
        self.std_floor = float(std_floor)
        self.include_top_level_b2 = bool(include_top_level_b2)
        self.include_nesting = bool(include_nesting)
        self.normalize_variadic_stdlib_kw = bool(normalize_variadic_stdlib_kw)
        self.fail_closed_on_cold_start = bool(fail_closed_on_cold_start)
        self.boundary_resolver = boundary_resolver or infer_trust_boundary
        self.language_resolver = language_resolver or infer_language
        self.shuffle_val_split = bool(shuffle_val_split)
        self.seed = int(seed)

        default_extractors: Dict[str, ExtractorFn] = {
            "python": exp13.extract_scoped_diff_and_delta,
            "typescript": extract_js_ts_diff_and_delta,
            "javascript": extract_js_ts_diff_and_delta,
        }
        if extractors:
            default_extractors.update(extractors)
        self.extractors = default_extractors
        self.partitions: Dict[Tuple[str, str], PartitionBaseline] = {}

    def _partition_key(self, unit: DiffUnit) -> Tuple[str, str]:
        lang = unit.language or self.language_resolver(unit.rel_path)
        boundary = unit.trust_boundary or self.boundary_resolver(unit.rel_path)
        return lang, boundary

    def _resolve_unit_kind(self, unit: DiffUnit, lang: str) -> Optional[str]:
        if unit.unit_kind is not None:
            return unit.unit_kind
        if lang == "python":
            return infer_python_unit_kind(unit.old_code, unit.new_code)
        return None

    def _extract_unit(self, unit: DiffUnit, lang: str) -> Tuple[bool, List[str], np.ndarray]:
        if unit.toks is not None and unit.d9 is not None and unit.ok_ast is not None:
            return bool(unit.ok_ast), list(unit.toks), np.asarray(unit.d9, dtype=np.float32)
        extractor = self.extractors.get(lang)
        if extractor is None:
            return False, [f"LANG:{lang}", "EXTRACTOR:UNAVAILABLE"], np.zeros(exp13.DELTA_DIM, dtype=np.float32)
        ok_ast, toks, _, _, d9 = extractor(
            unit.old_code,
            unit.new_code,
            unit.rel_path,
            old_file_ctx=unit.old_file_ctx,
            new_file_ctx=unit.new_file_ctx,
            include_nesting=self.include_nesting,
            old_file_aliases=unit.old_file_aliases,
            new_file_aliases=unit.new_file_aliases,
            normalize_variadic_stdlib_kw=self.normalize_variadic_stdlib_kw,
        )
        return bool(ok_ast), list(toks), np.asarray(d9, dtype=np.float32)

    def fit(
        self,
        train_units: Sequence[DiffUnit],
        val_units: Optional[Sequence[DiffUnit]] = None,
    ) -> Dict[Tuple[str, str], PartitionBaseline]:
        grouped_train: Dict[Tuple[str, str], List[DiffUnit]] = {}
        for u in train_units:
            grouped_train.setdefault(self._partition_key(u), []).append(u)

        grouped_val: Dict[Tuple[str, str], List[DiffUnit]] = {}
        if val_units:
            for u in val_units:
                grouped_val.setdefault(self._partition_key(u), []).append(u)

        for key in sorted(set(grouped_train.keys()) | set(grouped_val.keys())):
            lang, boundary = key
            p_train = grouped_train.get(key, [])
            p_val = grouped_val.get(key, [])

            extracted_train: List[Tuple[DiffUnit, Optional[str], bool, List[str], np.ndarray]] = []
            for u in p_train:
                ukind = self._resolve_unit_kind(u, lang)
                ok_ast, toks, d9 = self._extract_unit(u, lang)
                extracted_train.append((u, ukind, ok_ast, toks, d9))

            in_place_train = [
                (u, ukind, ok_ast, toks, d9)
                for (u, ukind, ok_ast, toks, d9) in extracted_train
                if ok_ast and exp13.is_b2_unit_eligible(
                    unit_name=u.unit_name,
                    unit_kind=ukind,
                    is_in_place=u.is_in_place,
                    include_top_level=False,
                )[0]
            ]
            n_fit = len(in_place_train)
            if n_fit < self.min_baseline_units:
                self.partitions[key] = PartitionBaseline(
                    language=lang,
                    trust_boundary=boundary,
                    status="insufficient_baseline",
                    n_total_units=len(p_train),
                    n_in_place_fit_units=n_fit,
                    min_baseline_units=self.min_baseline_units,
                )
                continue

            tok_freq = Counter(
                t for (_, _, ok_ast, toks, _) in extracted_train if ok_ast for t in toks
            )
            safe_toks = frozenset(t for t, c in tok_freq.items() if c >= self.min_tok_freq)

            deltas_all = np.stack([d9 for (_, _, _, _, d9) in in_place_train])
            if p_val:
                in_place_val_d9 = []
                for u in p_val:
                    ukind = self._resolve_unit_kind(u, lang)
                    ok_ast, _, d9 = self._extract_unit(u, lang)
                    if ok_ast and exp13.is_b2_unit_eligible(
                        unit_name=u.unit_name,
                        unit_kind=ukind,
                        is_in_place=u.is_in_place,
                        include_top_level=False,
                    )[0]:
                        in_place_val_d9.append(d9)
                d_fit = deltas_all
                d_val = np.stack(in_place_val_d9) if in_place_val_d9 else deltas_all
            else:
                if self.shuffle_val_split:
                    rng = np.random.default_rng(self.seed)
                    order = rng.permutation(len(deltas_all))
                    deltas_all = deltas_all[order]
                n_val = max(2, int(round(len(deltas_all) * self.val_fraction)))
                n_val = min(n_val, max(1, len(deltas_all) - 2))
                d_fit = deltas_all[:-n_val]
                d_val = deltas_all[-n_val:]

            b2 = exp13.ShrinkageMahalanobisChannelB(
                std_floor=self.std_floor,
                include_top_level=self.include_top_level_b2,
            ).fit(d_fit)
            p95_val, tau_b = b2.calibrate(d_val)

            self.partitions[key] = PartitionBaseline(
                language=lang,
                trust_boundary=boundary,
                status="ready",
                n_total_units=len(p_train),
                n_in_place_fit_units=n_fit,
                min_baseline_units=self.min_baseline_units,
                seen_safe_toks=safe_toks,
                b2=b2,
                tau_b=float(tau_b),
                p95_val=float(p95_val),
                n_safe_toks=len(safe_toks),
            )
        return dict(self.partitions)

    def get_partition_status(self, language: str, trust_boundary: str) -> Dict[str, Any]:
        key = (language, trust_boundary)
        pb = self.partitions.get(key)
        if pb is None:
            return {
                "partition": key,
                "status": "insufficient_baseline",
                "n_total_units": 0,
                "n_in_place_fit_units": 0,
                "min_baseline_units": self.min_baseline_units,
                "n_safe_toks": 0,
                "tau_b": None,
            }
        return {
            "partition": key,
            "status": pb.status,
            "n_total_units": pb.n_total_units,
            "n_in_place_fit_units": pb.n_in_place_fit_units,
            "min_baseline_units": pb.min_baseline_units,
            "n_safe_toks": pb.n_safe_toks,
            "tau_b": (pb.tau_b if pb.status == "ready" else None),
        }

    def score_unit(
        self,
        unit: DiffUnit,
        *,
        include_top_level_b2: Optional[bool] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        key = self._partition_key(unit)
        lang, boundary = key
        pb = self.partitions.get(key)
        if pb is None or pb.status != "ready" or pb.b2 is None:
            n_fit = pb.n_in_place_fit_units if pb is not None else 0
            blocked = bool(self.fail_closed_on_cold_start)
            return {
                "status": "insufficient_baseline",
                "cold_start": True,
                "partition": key,
                "partition_fit_units": n_fit,
                "min_baseline_units": self.min_baseline_units,
                "ok_ast": True,
                "n_oov": 0,
                "oov_toks": [],
                "oov_blk": False,
                "nb": 0.0,
                "ch_b_blk": False,
                "b2_scored": False,
                "b2_skip_reason": "insufficient_baseline",
                "blocked": blocked,
                "joint": 0.0,
                "trig": "INSUFFICIENT_BASELINE",
                "gate_ms": float((time.perf_counter() - t0) * 1000.0),
                "b_ms": 0.0,
            }

        ukind = self._resolve_unit_kind(unit, lang)
        ok_ast, toks, d9 = self._extract_unit(unit, lang)
        oov_toks = [t for t in toks if t not in pb.seen_safe_toks]
        oov_blk = (not ok_ast) or (len(oov_toks) > 0)

        eff_inc_tl = self.include_top_level_b2 if include_top_level_b2 is None else bool(include_top_level_b2)
        tb0 = time.perf_counter()
        res_b = pb.b2.score_unit(
            d9,
            unit_name=unit.unit_name,
            unit_kind=ukind,
            is_in_place=unit.is_in_place,
            include_top_level=eff_inc_tl,
        )
        b_ms = (time.perf_counter() - tb0) * 1000.0

        nb = float(res_b["normalized"])
        ch_b_blk = bool(res_b["blocked"])
        blocked = bool(oov_blk or ch_b_blk)
        joint = max(1.01 if oov_blk else 0.0, nb)
        return {
            "status": "ready",
            "cold_start": False,
            "partition": key,
            "partition_fit_units": pb.n_in_place_fit_units,
            "min_baseline_units": pb.min_baseline_units,
            "ok_ast": bool(ok_ast),
            "n_oov": len(oov_toks),
            "oov_toks": oov_toks,
            "oov_blk": bool(oov_blk),
            "nb": nb,
            "ch_b_blk": ch_b_blk,
            "b2_scored": bool(res_b["scored"]),
            "b2_skip_reason": res_b["skip_reason"],
            "blocked": blocked,
            "joint": float(joint),
            "trig": (
                "NONE"
                if not blocked
                else (
                    "BOTH(OOV+B2)"
                    if (oov_blk and ch_b_blk)
                    else ("SET_OOV" if oov_blk else "CH_B(B2)")
                )
            ),
            "gate_ms": float((time.perf_counter() - t0) * 1000.0),
            "b_ms": float(b_ms),
        }

    def score(
        self,
        old_code: str,
        new_code: str,
        rel_path: str,
        old_file_ctx: str = "",
        new_file_ctx: str = "",
        *,
        unit_name: Optional[str] = None,
        unit_kind: Optional[str] = None,
        is_in_place: bool = True,
        language: Optional[str] = None,
        trust_boundary: Optional[str] = None,
        old_file_aliases: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None,
        new_file_aliases: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None,
        include_top_level_b2: Optional[bool] = None,
    ) -> Dict[str, Any]:
        unit = DiffUnit(
            rel_path=rel_path,
            old_code=old_code,
            new_code=new_code,
            old_file_ctx=old_file_ctx,
            new_file_ctx=new_file_ctx,
            unit_name=unit_name,
            unit_kind=unit_kind,
            is_in_place=is_in_place,
            language=language,
            trust_boundary=trust_boundary,
            old_file_aliases=old_file_aliases,
            new_file_aliases=new_file_aliases,
        )
        return self.score_unit(unit, include_top_level_b2=include_top_level_b2)

    def score_file_diff(
        self,
        old_src: str,
        new_src: str,
        rel_path: str,
        *,
        trust_boundary: Optional[str] = None,
        include_top_level_b2: Optional[bool] = None,
    ) -> Dict[str, Any]:
        lang = self.language_resolver(rel_path)
        boundary = trust_boundary or self.boundary_resolver(rel_path)
        if lang == "python":
            units = extract_python_file_units(old_src, new_src, rel_path, trust_boundary=boundary)
        else:
            units = [
                DiffUnit(
                    rel_path=rel_path,
                    old_code=old_src,
                    new_code=new_src,
                    old_file_ctx=old_src,
                    new_file_ctx=new_src,
                    unit_name="<top_level>",
                    unit_kind="top_level",
                    is_in_place=bool(old_src),
                    language=lang,
                    trust_boundary=boundary,
                )
            ]

        unit_results = [
            {
                "unit_name": u.unit_name,
                "unit_kind": u.unit_kind,
                "is_in_place": u.is_in_place,
                **self.score_unit(u, include_top_level_b2=include_top_level_b2),
            }
            for u in units
        ]
        st = self.get_partition_status(lang, boundary)
        return {
            "rel_path": rel_path,
            "partition": (lang, boundary),
            "status": st["status"],
            "cold_start": st["status"] != "ready",
            "blocked": any(r["blocked"] for r in unit_results),
            "n_units": len(unit_results),
            "units": unit_results,
        }
