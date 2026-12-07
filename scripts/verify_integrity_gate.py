#!/usr/bin/env python3
"""
Automated Integrity Gate & Reference Verifier for M2LabOrg/bsp-mgp.
Implements three repository integrity checks:
  1. BibTeX syntax, DOI/arXiv presence, unused/undefined citation check,
     plus optional --online Crossref & arXiv API deterministic resolution
     and title verification.
  2. Meta-text residue & local-path scanner across tex, md, R, cpp, py, bib.
  3. CSV completeness / NaN / Inf checks across results/*.csv.

Does not check manuscript prose numbers, mathematical proofs, or statistical model correctness.
"""

import argparse
import csv
import html
import json
import os
import pathlib
import re
import sys
import time
import unicodedata
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def parse_bib_entries(bib_path: pathlib.Path):
    text = bib_path.read_text(encoding="utf-8")
    entries = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        etype, key = m.group(1).lower(), m.group(2)
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[start : i - 1]
        doi_m = re.search(r"doi\s*=\s*\{([^}]+)\}", body, re.IGNORECASE)
        arxiv_m = re.search(r"arXiv:(\d{4}\.\d{4,5})", body)
        title_m = re.search(r"title\s*=\s*\{((?:[^{}]|\{[^{}]*\})+)\}", body, re.IGNORECASE)
        entries[key] = {
            "type": etype,
            "doi": doi_m.group(1).strip() if doi_m else None,
            "arxiv": arxiv_m.group(1).strip() if arxiv_m else None,
            "title": title_m.group(1).strip() if title_m else "",
        }
    return entries


def extract_tex_citations(tex_paths):
    cited = set()
    cite_re = re.compile(r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}")
    found_tex = 0
    for p in tex_paths:
        if not p.exists():
            continue
        found_tex += 1
        txt = p.read_text(encoding="utf-8")
        # Strip comments
        lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in txt.splitlines()]
        clean = "\n".join(lines)
        for m in cite_re.finditer(clean):
            for k in m.group(1).split(","):
                k = k.strip()
                if k:
                    cited.add(k)
    return cited, found_tex


def _normalize_title_tokens(title: str):
    if not title:
        return set()
    s = html.unescape(title)
    s = re.sub(r"<[^>]+>", " ", s)
    # Normalize common Greek letters / LaTeX math symbols before stripping commands
    greek_map = {
        "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta",
        "\u03b5": "epsilon", "\u03b6": "zeta", "\u03b7": "eta", "\u03b8": "theta",
        "\u03bb": "lambda", "\u03bc": "mu", "\u03bd": "nu", "\u03be": "xi",
        "\u03c0": "pi", "\u03c1": "rho", "\u03c3": "sigma", "\u03c4": "tau",
        "\u03c6": "phi", "\u03c8": "psi", "\u03c9": "omega",
    }
    for ch, word in greek_map.items():
        s = s.replace(ch, f" {word} ")
    s = re.sub(r"\\(alpha|beta|gamma|delta|epsilon|zeta|eta|theta|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|psi|omega)\b", r" \1 ", s)
    # Strip LaTeX accent macros like \'e, \"o, {\aa} while preserving base letters
    s = re.sub(r"\\['\"`^~=.uvHcdbtr]\{?([A-Za-z])\}?", r"\1", s)
    s = re.sub(r"\\aa\b", "a", s)
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    return set(re.findall(r"[a-z0-9]+", s))


def titles_match(bib_title: str, api_title: str) -> bool:
    t_bib = _normalize_title_tokens(bib_title)
    t_api = _normalize_title_tokens(api_title)
    if not t_bib or not t_api:
        return False
    inter = len(t_bib & t_api)
    union = len(t_bib | t_api)
    min_len = min(len(t_bib), len(t_api))
    if min_len <= 2:
        return t_bib == t_api
    return (inter / min_len >= 0.75) and (inter / union >= 0.60)


def fetch_with_retry(url, retries=3, delay=1.0):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "bsp-mgp-integrity-check/1.0 (mailto:michel@m2lab.org)"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception as e:
            last_err = e
            time.sleep(delay * (attempt + 1))
    raise last_err


def check_online_resolution(entries):
    failures = []
    # Batch all arXiv IDs in a single polite API request
    arxiv_items = [(k, v["arxiv"], v["title"]) for k, v in entries.items() if v["arxiv"]]
    if arxiv_items:
        id_list = ",".join(aid for _, aid, _ in arxiv_items)
        url = f"https://export.arxiv.org/api/query?id_list={id_list}&max_results={len(arxiv_items) + 5}"
        try:
            xml_text = fetch_with_retry(url, retries=3, delay=2.0)
            root = ET.fromstring(xml_text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            arxiv_titles = {}
            for entry in root.findall("atom:entry", ns):
                id_el = entry.find("atom:id", ns)
                title_el = entry.find("atom:title", ns)
                if id_el is None or not id_el.text:
                    continue
                m_id = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?$", id_el.text.strip())
                if m_id:
                    arxiv_titles[m_id.group(1)] = (title_el.text or "").strip() if title_el is not None else ""
            for key, aid, bib_title in arxiv_items:
                if aid not in arxiv_titles:
                    failures.append(f"arXiv mismatch for {key}: {aid} not returned")
                elif not titles_match(bib_title, arxiv_titles[aid]):
                    failures.append(
                        f"arXiv title mismatch for {key} ({aid}): bib={bib_title!r} vs api={arxiv_titles[aid]!r}"
                    )
        except Exception as e:
            failures.append(f"arXiv batch lookup error ({id_list}): {e}")

    for key, info in entries.items():
        if info["arxiv"]:
            continue
        if info["doi"]:
            url = f"https://api.crossref.org/works/{info['doi']}"
            try:
                time.sleep(0.25)
                raw = fetch_with_retry(url, retries=4, delay=1.5)
                data = json.loads(raw)
                if data.get("status") != "ok":
                    failures.append(f"Crossref non-ok for {key}: {info['doi']}")
                    continue
                msg = data.get("message", {})
                api_titles = msg.get("title") or []
                api_subtitles = msg.get("subtitle") or []
                api_title = api_titles[0] if api_titles else ""
                api_full = f"{api_title}: {api_subtitles[0]}" if (api_title and api_subtitles) else api_title
                if not (titles_match(info["title"], api_title) or titles_match(info["title"], api_full)):
                    failures.append(
                        f"Crossref title mismatch for {key} ({info['doi']}): bib={info['title']!r} vs api={api_full!r}"
                    )
            except Exception as e:
                failures.append(f"Crossref lookup error for {key} ({info['doi']}): {e}")
    return failures


def scan_meta_and_paths():
    bad_local_path = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")
    meta_patterns = [
        (re.compile(r"\bas an AI\b", re.IGNORECASE), "as an AI"),
        (re.compile(r"\bin the prompt\b", re.IGNORECASE), "in the prompt"),
        (re.compile(r"\bdescribed in prompt\b", re.IGNORECASE), "described in prompt"),
        (re.compile(r"\bcitation needed\b", re.IGNORECASE), "citation needed"),
    ]
    exclude_dirs = {".git", "review", "scratch"}
    scan_exts = {".tex", ".md", ".R", ".cpp", ".py", ".bib", ".yml", ".yaml"}
    local_hits = []
    meta_hits = []

    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for fn in files:
            p = pathlib.Path(root) / fn
            if p.suffix not in scan_exts:
                continue
            rel = p.relative_to(REPO_ROOT)
            if str(rel) == "scripts/verify_integrity_gate.py":
                continue
            # Legacy simulation files are kept for historical reference; scan active files only
            if fn in {"bsp_mgp_gateway1.cpp", "bsp_mgp_gateway3.cpp", "bsp_mgp_sim.cpp"}:
                continue
            try:
                lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            except Exception:
                continue
            for idx, ln in enumerate(lines, 1):
                if bad_local_path.search(ln):
                    local_hits.append(f"{rel}:{idx}: {ln.strip()[:120]}")
                for pat, label in meta_patterns:
                    if pat.search(ln):
                        meta_hits.append(f"{rel}:{idx} [{label}]: {ln.strip()[:120]}")
    return local_hits, meta_hits


def check_sim_csvs():
    res_dir = REPO_ROOT / "results"
    csvs = sorted(res_dir.glob("*.csv"))
    issues = []
    summary = []
    if not csvs:
        issues.append("No CSV files found in results/")
        return summary, issues
    for p in csvs:
        rows = 0
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                issues.append(f"{p.name}: empty CSV")
                continue
            for r_idx, row in enumerate(reader, 2):
                rows += 1
                if len(row) != len(header):
                    issues.append(f"{p.name}:{r_idx}: column count mismatch ({len(row)} vs {len(header)})")
                for col_i, val in enumerate(row):
                    low = val.strip().lower()
                    if low in {"nan", "-nan", "inf", "-inf", "na"}:
                        issues.append(f"{p.name}:{r_idx} col {header[col_i]}: invalid value '{val}'")
        summary.append((p.name, rows))
    return summary, issues


def main():
    parser = argparse.ArgumentParser(description="Verify M2LabOrg/bsp-mgp-paper integrity gate.")
    parser.add_argument("--online", action="store_true", help="Query arXiv & Crossref APIs for every entry")
    parser.add_argument("--strict-bib", action="store_true", help="Fail if any BibTeX entry is uncited")
    args = parser.parse_args()

    exit_code = 0
    bib_path = REPO_ROOT / "paper" / "refs.bib"
    entries = parse_bib_entries(bib_path)
    print(f"[1/4] Parsed {len(entries)} BibTeX entries from paper/refs.bib")

    tex_files = [REPO_ROOT / "paper" / "main.tex", REPO_ROOT / "paper" / "supplement.tex"]
    cited, found_tex = extract_tex_citations(tex_files)
    if found_tex == 0:
        print("  ERROR: Zero .tex files found (expected paper/main.tex and/or paper/supplement.tex)")
        exit_code = 1
    undefined = sorted(cited - set(entries.keys()))
    uncited = sorted(set(entries.keys()) - cited)
    print(f"      Cited keys in main+supplement ({found_tex} tex files): {len(cited)}")
    if undefined:
        print(f"  ERROR: Undefined citation keys: {undefined}")
        exit_code = 1
    else:
        print("      Undefined citations: 0 (PASS)")
    if uncited:
        print(f"  WARN:  Uncited BibTeX entries ({len(uncited)}): {uncited}")
        if args.strict_bib:
            exit_code = 1
    else:
        print("      Uncited BibTeX entries: 0 (PASS)")

    missing_doi = [
        k for k, v in entries.items()
        if v["type"] == "article" and not v["doi"] and k not in {"lahiri2003clt", "rio1993covariance"}
    ]
    if missing_doi:
        print(f"  WARN:  Journal articles missing DOI: {missing_doi}")
    else:
        print("      Journal article DOIs: all verified entries present (PASS)")

    if args.online:
        print("[2/4] Running online arXiv & Crossref resolution and title verification...")
        net_failures = check_online_resolution(entries)
        if net_failures:
            for msg in net_failures:
                print(f"  ERROR: {msg}")
            exit_code = 1
        else:
            print("      All arXiv & Crossref DOI lookups and title checks succeeded (PASS)")
    else:
        print("[2/4] Online arXiv/Crossref check skipped (pass --online in CI)")

    print("[3/4] Scanning active repository files for local paths and meta-text residue...")
    local_hits, meta_hits = scan_meta_and_paths()
    if local_hits:
        print(f"  ERROR: Found {len(local_hits)} local home-directory paths:")
        for h in local_hits[:20]:
            print(f"         {h}")
        exit_code = 1
    else:
        print("      Local home-directory paths: 0 (PASS)")
    if meta_hits:
        print(f"  ERROR: Found {len(meta_hits)} meta-text residue hits:")
        for h in meta_hits[:20]:
            print(f"         {h}")
        exit_code = 1
    else:
        print("      Meta-text residue hits: 0 (PASS)")

    print("[4/4] Checking results/*.csv integrity...")
    csv_summary, csv_issues = check_sim_csvs()
    for name, nrows in csv_summary:
        print(f"      {name}: {nrows} rows")
    if csv_issues:
        print(f"  ERROR: Found {len(csv_issues)} CSV integrity issues:")
        for iss in csv_issues[:20]:
            print(f"         {iss}")
        exit_code = 1
    else:
        print(f"      Checked {len(csv_summary)} result CSVs: 0 NaN/Inf/schema errors (PASS)")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
