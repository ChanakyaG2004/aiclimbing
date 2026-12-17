"""Browser test for the hold picker (uses your installed Google Chrome, headless).

Opens a hand-labeled sample wall, clicks real holds, and checks the automatic outlines
match the hand-drawn ones, plus select / smaller / larger / delete / undo / save / reload.

Start the server first:  ./run.sh
Then:                    .venv/bin/python tests/ui_smoke.py [screenshot_dir]
"""
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climbing.annotations import load_holds  # noqa: E402

BASE = "http://localhost:8000"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "ui"
OUT.mkdir(parents=True, exist_ok=True)
LABELED_PHOTO = ROOT / "data" / "raw" / "gym_holds" / "bh" / "0074.jpg"


def upload(path: Path) -> str:
    boundary = "----holdpicker"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            "Content-Type: image/jpeg\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{BASE}/api/photos", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)["id"]


def saved(photo_id: str) -> dict:
    with urllib.request.urlopen(f"{BASE}/api/photos/{photo_id}") as r:
        return json.load(r)


def inner_point(poly):
    """Interior point farthest from the hold's edge (where a person would click)."""
    x, y, w, h = cv2.boundingRect(poly)
    m = np.zeros((h + 2, w + 2), np.uint8)
    cv2.fillPoly(m, [poly - [x - 1, y - 1]], 1)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    yy, xx = np.unravel_index(np.argmax(d), d.shape)
    return x - 1 + xx, y - 1 + yy


def iou(p1, p2, shape):
    a, b = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    cv2.fillPoly(a, [np.asarray(p1, np.int32)], 1)
    cv2.fillPoly(b, [np.asarray(p2, np.int32)], 1)
    return (a & b).sum() / max((a | b).sum(), 1)


def main() -> None:
    # One labeled route (the cream one, route 10), bottom to top. Mark: the 2 lowest holds as
    # plain holds, the next 2 as START, 3 middle holds as plain holds, the top hold as FINISH.
    route = sorted([h for h in load_holds("bh")["0074.jpg"] if h.route_id == "10"],
                   key=lambda h: -h.center[1])
    mid = route[4:-1]
    gt = route[:2] + route[2:4] + [mid[len(mid) // 4], mid[len(mid) // 2], mid[3 * len(mid) // 4]] + route[-1:]
    roles = ["1", "1", "2", "2", "1", "1", "1", "3"]   # 1 = hold, 2 = start, 3 = finish

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(BASE)
        page.wait_for_function("document.querySelectorAll('#samples .card').length >= 30")
        page.screenshot(path=OUT / "0_home.png")
        page.goto(f"{BASE}/#/photo/{upload(LABELED_PHOTO)}")
        expect(page.locator("#editor")).to_be_visible()
        expect(page.locator("#save-status")).to_contain_text("Ready", timeout=120_000)
        photo = page.evaluate("state.photo")
        scale = photo["width"] / 2800  # uploads are resized from the 2800px original
        box = page.locator("#canvas").bounding_box()

        def screen(x, y):
            v = page.evaluate("state.view")
            return box["x"] + x * v["s"] + v["tx"], box["y"] + y * v["s"] + v["ty"]

        clicks = [np.array(inner_point(h.polygon)) * scale for h in gt]
        for pt, key in zip(clicks, roles):
            page.keyboard.press(key)
            page.mouse.click(*screen(*pt))
        expect(page.locator("#counts")).to_contain_text("8 holds · 2 start · 1 finish", timeout=20_000)
        expect(page.locator("#save-status")).to_contain_text("Saved", timeout=5000)
        page.screenshot(path=OUT / "1_outlined.png")

        # Outlines arrive in whatever order the server finishes them, so line saved holds
        # back up with the clicks by their click point.
        saved_holds = saved(photo["id"])["climb"]["holds"]
        holds = [min(saved_holds, key=lambda hd: (hd["x"] - pt[0]) ** 2 + (hd["y"] - pt[1]) ** 2)
                 for pt in clicks]
        shape = (photo["height"], photo["width"])
        ious = [iou(hd["polygon"], (g.polygon * scale).astype(np.int32), shape) for hd, g in zip(holds, gt)]
        print("outline IoU vs hand-drawn:", " ".join(f"{v:.2f}" for v in ious))
        assert sum(v > 0.6 for v in ious) >= 6, ious
        roles_saved = [hd["role"] for hd in holds]
        print("roles:", roles_saved)
        assert roles_saved == ["hold", "hold", "start", "start", "hold", "hold", "hold", "finish"], roles_saved

        # Click inside an outlined hold -> selects it (not a new hold)
        target = holds[0]
        page.mouse.click(*screen(target["x"], target["y"]))
        expect(page.locator("#delete")).to_be_enabled()
        expect(page.locator("#counts")).to_contain_text("8 holds")
        expect(page.locator("#reason")).to_contain_text("Selected: hand or foot hold")

        # Larger / smaller swap the outline
        before = page.evaluate("state.holds[state.selected].polygon")
        page.keyboard.press("]")
        page.wait_for_timeout(300)
        after = page.evaluate("state.holds[state.selected].polygon")
        status = page.inner_text("#save-status")
        assert after != before or "largest" in status, status
        page.keyboard.press("[")
        page.wait_for_timeout(300)

        # Change type, delete, undo
        page.get_by_role("radio", name="Finish").click()
        expect(page.locator("#counts")).to_contain_text("2 finish")
        page.keyboard.press("Backspace")
        expect(page.locator("#counts")).to_contain_text("7 holds")
        page.locator("#undo").click()
        expect(page.locator("#counts")).to_contain_text("8 holds · 2 start · 2 finish")

        # Pan + zoom must not add holds
        page.mouse.move(box["x"] + 60, box["y"] + 60)
        page.mouse.down()
        page.mouse.move(box["x"] + 160, box["y"] + 120, steps=8)
        page.mouse.up()
        page.mouse.wheel(0, -300)
        page.wait_for_timeout(200)
        expect(page.locator("#counts")).to_contain_text("8 holds")

        page.fill("#climb-name", "Outline test")
        expect(page.locator("#save-status")).to_contain_text("Saved", timeout=5000)
        page.reload()
        expect(page.locator("#counts")).to_contain_text("8 holds")
        assert page.input_value("#climb-name") == "Outline test"
        page.locator("#fit").click()
        page.screenshot(path=OUT / "2_reloaded.png")
        assert not errors, errors
        browser.close()
    print("OK  (photo", photo["id"], ") screenshots in", OUT)


if __name__ == "__main__":
    main()
