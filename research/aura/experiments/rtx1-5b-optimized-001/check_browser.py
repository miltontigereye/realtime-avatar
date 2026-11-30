"""Real Chrome playback check against the public demo; run in an isolated Playwright env."""
import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser()
parser.add_argument("--base", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
output = Path(args.output)
output.mkdir(parents=True, exist_ok=False)
started = time.perf_counter()
errors = []
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
        args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto(args.base, wait_until="domcontentloaded", timeout=60000)
        assert page.locator('input[name="model"][value="aura-5b"]').is_checked()
        page.locator("#sample").wait_for(state="visible")
        page.locator("#sample").click(timeout=30000)
        page.wait_for_function("document.querySelector('#video').currentTime > 1", timeout=600000)
        page.locator("#download").wait_for(state="visible", timeout=180000)
        video = page.locator("#video").evaluate("v => ({width:v.videoWidth,height:v.videoHeight,currentTime:v.currentTime,readyState:v.readyState,error:v.error?.message||null,decodedVideoFrames:v.getVideoPlaybackQuality().totalVideoFrames,audioDecodedBytes:v.webkitAudioDecodedByteCount})")
        assert (video["width"], video["height"]) == (1280, 704), video
        assert video["decodedVideoFrames"] > 0 and video["audioDecodedBytes"] > 0, video
        assert not video["error"] and not errors, (video, errors)
        assert not page.locator("#error").is_visible(), page.locator("#error").inner_text()
        report = {"base": args.base, "browser": browser.version, "model": page.locator("#model-label").inner_text(),
                  "video": video, "javascript_errors": errors, "seconds": time.perf_counter() - started,
                  "download": page.locator("#download").get_attribute("href"),
                  "config_after": page.request.get(args.base + "/api/config").json(),
                  "scope": "Sample audio through real Chrome UI, HTTPS/WebSocket and MSE video/audio decoding; not human A/V review or a throughput benchmark."}
        page.screenshot(path=str(output / "browser.png"), full_page=True)
        (output / "result.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    except Exception:
        page.screenshot(path=str(output / "failure.png"), full_page=True)
        (output / "errors.json").write_text(json.dumps(errors))
        raise
    finally:
        browser.close()
