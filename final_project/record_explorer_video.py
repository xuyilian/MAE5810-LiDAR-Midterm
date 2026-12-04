"""Record the interactive explorer's 3D replay as MP4 videos (headless Chrome + ffmpeg).

    python record_explorer_video.py                       # both scenarios, every level
    python record_explorer_video.py --scenario fog --levels clear "70 m" "25 m" "12 m"

Each level's mission is stepped from start to finish (SIM_STEP simulated seconds per frame) while the camera
orbits slowly, then the finished state with the detected cuboids is held. Needs `pip install playwright`
and Google Chrome; ffmpeg comes from imageio-ffmpeg. Writes outputs/explorer3d_<scenario>.mp4.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "outputs", "scenario_explorer.html")
FPS, SIM_STEP, HOLD_S, ORBIT, CAM_DIST = 30, 0.5, 2.5, 0.0012, 42.0   # 0.5 sim-s per frame at 30 fps = 15x real time     # orbit: radians of camera azimuth per frame


def record(page, scenario, wanted, out, width):
    page.evaluate(f"explorerAPI.scenario({scenario!r})")
    info = page.evaluate("explorerAPI.info()")
    idx = [k for k, lab in enumerate(info["labels"]) if not wanted or lab.split(" (")[0] in wanted]
    clip = page.evaluate("""() => { const a = document.querySelector('.band'), r = a.getBoundingClientRect();
        return {x: 0, y: r.top + scrollY, width: Math.floor(r.width / 2) * 2, height: Math.floor(r.height / 2) * 2}; }""")
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "image2pipe",
                           "-framerate", str(FPS), "-i", "-", "-vf", f"scale={width}:-2:flags=lanczos",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", out],
                          stdin=subprocess.PIPE)
    page.evaluate(f"explorerAPI.cam({{dist: {CAM_DIST}, el: 0.66}})")      # closer than the page default: fog reads better
    cam = page.evaluate("explorerAPI.camState()")
    n = 0
    t0 = time.time()
    for k in idx:
        page.evaluate(f"explorerAPI.level({k})")
        t_end = page.evaluate("explorerAPI.info().tEnd")
        steps = int(t_end / SIM_STEP) + 1 + int(HOLD_S * FPS)
        for j in range(steps):
            cam["az"] += ORBIT
            page.evaluate(f"explorerAPI.cam({{az: {cam['az']}}}); explorerAPI.seek({min(j * SIM_STEP, t_end)})")
            ff.stdin.write(page.screenshot(clip=clip, type="jpeg", quality=93))
            n += 1
        print(f"  {scenario}: {info['labels'][k]} done ({n} frames, {time.time() - t0:.0f} s)", flush=True)
    ff.stdin.close()
    ff.wait()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["fog", "obstacles"], nargs="+", default=["fog", "obstacles"])
    ap.add_argument("--levels", nargs="*", help="level labels to include (default: all)")
    ap.add_argument("--width", type=int, default=1280, help="output video width in pixels")
    a = ap.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True,
                                    args=["--use-angle=metal", "--ignore-gpu-blocklist", "--enable-gpu"])    # GPU: ~10x faster than SwiftShader
        page = browser.new_page(viewport={"width": 1600, "height": 1300}, device_scale_factor=1)
        page.goto("file://" + PAGE)
        page.wait_for_function("window.explorerAPI !== undefined")
        page.evaluate("explorerAPI.start()")
        page.wait_for_timeout(1500)                       # web font
        for sc in a.scenario:
            out = os.path.join(HERE, "outputs", f"explorer3d_{sc}.mp4")
            n = record(page, sc, a.levels, out, a.width)
            print(f"wrote {os.path.relpath(out, HERE)} ({n} frames, {n / FPS:.0f} s)")
        browser.close()


if __name__ == "__main__":
    main()
