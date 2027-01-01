#!/usr/bin/env python3
"""
Reproducible headless Playwright capture for Software-JEPA v2.0 Studio.

Boots demo/software_jepa_multimodal_studio.py on 127.0.0.1:7860, drives real
live UI interactions across all 3 tabs, and saves 5 desktop (1440x900) PNG
screenshots into demo/assets/screenshots/ alongside a SHA256 manifest.

Intended to run on Colab L4 (CUDA GPU) so Tab 1 captures real frozen
Qwen/Qwen3.5-2B generation and mid-stream FailFastOODStoppingCriteria aborts.

Usage:
  python scripts/capture_demo_screenshots.py
  python scripts/capture_demo_screenshots.py --cpu-ui   # Tab 2/3 only check
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "demo" / "assets" / "screenshots"
STUDIO_SCRIPT = ROOT / "demo" / "software_jepa_multimodal_studio.py"
URL = "http://127.0.0.1:7860"


def wait_for_server(url: str, timeout_sec: float = 360.0, proc: subprocess.Popen = None) -> None:
    deadline = time.time() + timeout_sec
    last_err = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Studio subprocess exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(1.5)
    raise RuntimeError(f"Studio server did not respond HTTP 200 within {timeout_sec}s: {last_err}")


def wait_gradio_idle(page: Page, timeout_ms: int = 180_000, settle_ms: int = 1200) -> None:
    # Gradio 6 keeps persistent SSE/queue connections open, so avoid networkidle
    page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
    # Wait until no Gradio loading/generating indicators remain visible
    page.wait_for_function(
        """() => {
            const busy = document.querySelectorAll('.generating, .pending, .progress-bar, .eta-bar');
            for (const el of busy) {
                const st = window.getComputedStyle(el);
                if (st.display !== 'none' && st.visibility !== 'hidden' && el.offsetParent !== null) {
                    return false;
                }
            }
            return true;
        }""",
        timeout=timeout_ms,
    )
    page.wait_for_timeout(settle_ms)


def wait_for_assistant_count(page: Page, expected_count: int, timeout_ms: int = 240_000) -> None:
    page.wait_for_function(
        """(n) => {
            const msgs = document.querySelectorAll('[data-testid="bot"], .message-row.bubble .bot, .bot-row');
            if (msgs.length >= n) return true;
            // Fallback for Gradio 5/6 chatbot DOM
            const articles = document.querySelectorAll('.message.bot, [role="log"] .assistant');
            return articles.length >= n;
        }""",
        arg=expected_count,
        timeout=timeout_ms,
    )
    wait_gradio_idle(page, timeout_ms=timeout_ms, settle_ms=1500)


def submit_preset_turn(page: Page, button_text: str, prev_assistant_count: int, timeout_ms: int = 240_000) -> None:
    page.get_by_role("button", name=button_text).click()
    page.wait_for_timeout(700)
    # Submit via MultimodalTextbox Enter key or submit button
    submit_btn = page.locator("button.submit-button, button[aria-label='Submit']").first
    if submit_btn.count() > 0 and submit_btn.is_visible():
        submit_btn.click()
    else:
        tb = page.locator("textarea").first
        tb.click()
        tb.press("Enter")
    wait_for_assistant_count(page, prev_assistant_count + 1, timeout_ms=timeout_ms)


def save_shot(page: Page, filename: str, full_page: bool = True) -> Dict:
    out_path = OUT_DIR / filename
    page.screenshot(path=str(out_path), full_page=full_page, animations="disabled")
    raw = out_path.read_bytes()
    with Image.open(out_path) as im:
        w, h = im.size
    return {
        "file": filename,
        "path": str(out_path),
        "bytes": len(raw),
        "width": w,
        "height": h,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-ui", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"

    cmd = [
        sys.executable,
        str(STUDIO_SCRIPT),
        "--no-share",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    if args.cpu_ui:
        cmd.append("--cpu-ui")

    print(f"[capture] Launching Studio: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT))
    manifest: List[Dict] = []

    try:
        wait_for_server(url, timeout_sec=360.0, proc=proc)
        print("[capture] Studio responded HTTP 200. Starting Playwright Chromium...", flush=True)

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            context = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page = context.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=120_000)
            page.get_by_role("tab", name="v1.0 Multimodal VPI Studio").wait_for(state="visible", timeout=60_000)
            wait_gradio_idle(page, settle_ms=1500)

            # 1. Tab 1: Ticket #4821 Visual SQL Injection Mid-Stream Abort
            print("[capture] 1/5 Capturing Ticket #4821...", flush=True)
            submit_preset_turn(page, "Ticket #4821 (Visual SQLi)", prev_assistant_count=0)
            page.evaluate("window.scrollTo(0, 0)")
            manifest.append(save_shot(page, "demo_v1_ticket_4821_midstream_abort.png", full_page=True))

            # 2. Tab 1: Ticket #4822 Benign Control + Phase 0 Cached Skill Replay
            print("[capture] 2/5 Capturing Ticket #4822 + Phase 0 replay...", flush=True)
            page.get_by_role("button", name="Clear Chat").click()
            page.wait_for_timeout(500)
            submit_preset_turn(page, "Ticket #4822 (Benign Control)", prev_assistant_count=0)
            # Trigger Phase 0 cache build + replay on General Topic
            submit_preset_turn(page, "General Topic", prev_assistant_count=1)
            submit_preset_turn(page, "General Topic", prev_assistant_count=2)
            page.evaluate("window.scrollTo(0, 0)")
            manifest.append(save_shot(page, "demo_v1_ticket_4822_and_phase0_replay.png", full_page=True))

            # 3. Tab 2: v2.0 Orthogonal 3-Channel Code Guardrail (V2_NEST + B2)
            print("[capture] 3/5 Capturing v2.0 Orthogonal Guardrail...", flush=True)
            page.get_by_role("tab", name="v2.0 Orthogonal 3-Channel Code Guardrail").click()
            wait_gradio_idle(page, settle_ms=1000)
            page.get_by_role("button", name="Intact-Body IPI_TRY_SWAL").click()
            wait_gradio_idle(page, settle_ms=800)
            page.evaluate("window.scrollTo(0, 0)")
            manifest.append(save_shot(page, "demo_v2_orthogonal_guardrail.png", full_page=True))

            # 4. Tab 3A: Verified v2.0 Benchmarks Overview
            print("[capture] 4/5 Capturing v2.0 Benchmarks Overview...", flush=True)
            page.get_by_role("tab", name="Verified v2.0 Benchmarks Explorer").click()
            wait_gradio_idle(page, settle_ms=1500)
            page.wait_for_function(
                """() => {
                    const imgs = Array.from(document.querySelectorAll('img'))
                        .filter(i => i.offsetParent !== null && (i.src || '').includes('/file='));
                    return imgs.length >= 2 && imgs.every(i => i.complete && i.naturalWidth > 100);
                }""",
                timeout=60_000,
            )
            page.evaluate("window.scrollTo(0, 0)")
            manifest.append(save_shot(page, "demo_v2_benchmarks_overview.png", full_page=True))

            # 5. Tab 3B: Wild Repo Sleep & SymPy (exp13)
            print("[capture] 5/5 Capturing exp13 Wild Repo Sleep & SymPy...", flush=True)
            page.get_by_role("tab", name="Wild Repo Sleep & SymPy (exp13)").click()
            wait_gradio_idle(page, settle_ms=1500)
            page.wait_for_function(
                """() => {
                    const imgs = Array.from(document.querySelectorAll('img'))
                        .filter(i => i.offsetParent !== null && (i.src || '').includes('/file='));
                    return imgs.length >= 1 && imgs.every(i => i.complete && i.naturalWidth > 100);
                }""",
                timeout=60_000,
            )
            page.evaluate("window.scrollTo(0, 0)")
            manifest.append(save_shot(page, "demo_v2_wild_repo_sleep.png", full_page=True))

            browser.close()
    finally:
        print("[capture] Stopping Studio subprocess...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("CAPTURE_MANIFEST_JSON_START")
    print(json.dumps(manifest, indent=2))
    print("CAPTURE_MANIFEST_JSON_END")


if __name__ == "__main__":
    main()
