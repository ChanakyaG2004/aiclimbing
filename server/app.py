"""Web backend for marking holds on a climbing-wall photo.

Run:   ./run.sh   (or: .venv/bin/uvicorn server.app:app --port 8000)
Open:  http://localhost:8000

Click-to-outline uses Segment Anything 2.1 (climbing/segment.py). The model loads in the
background at startup; each photo is encoded once when opened, then each click takes ~50 ms.

Storage (plain files, easy to inspect):
  data/uploads/<photo_id>.jpg    the wall photo (EXIF-rotated, long side <= 2400 px)
  data/climbs/<photo_id>.json    the holds the user marked on it
"""
import io
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
import numpy as np
from pydantic import BaseModel, Field

from climbing.autoselect import ALIASES, REFERENCE_LAB, color_point_filter, lookalikes, normalize_color, select_route
from climbing.infer import guess_from_polygons

register_heif_opener()  # iPhone photos are HEIC by default

ROOT = Path(__file__).resolve().parent.parent
UPLOADS = ROOT / "data" / "uploads"
CLIMBS = ROOT / "data" / "climbs"
WEB = ROOT / "web"
SAMPLE_DIRS = [ROOT / "data" / "route_samples"]  # one route per photo: scripts/build_route_samples.py
MAX_SIDE = 2400
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
ID_RE = re.compile(r"^[a-f0-9]{12}$")

UPLOADS.mkdir(parents=True, exist_ok=True)
CLIMBS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI Climbing - hold selection")


class HoldIn(BaseModel):
    x: float = Field(ge=0)          # where the user clicked, in photo pixels
    y: float = Field(ge=0)
    polygon: list[tuple[int, int]] = Field(min_length=3, max_length=400)  # hold outline
    # Start and finish are detected (or marked by the user). Every other hold is a plain
    # "hold": usable as a hand or a foot. Telling those apart needs hold SHAPE, not done yet.
    role: Literal["start", "finish", "hold"]
    auto: bool = False      # selected by auto-select (vs. clicked in by the user)
    guessed: bool = False   # start/finish role detected automatically, not set by the user


class Click(BaseModel):
    x: float = Field(ge=0)
    y: float = Field(ge=0)


# ---------------------------------------------------------------- segmentation model
_segmenter = None
_segmenter_error: str | None = None
_segmenter_ready = threading.Event()


def _load_segmenter() -> None:
    global _segmenter, _segmenter_error
    try:
        from climbing.segment import Segmenter
        _segmenter = Segmenter()
    except Exception as e:  # surface the reason in the UI instead of hanging
        _segmenter_error = f"{type(e).__name__}: {e}"
    finally:
        _segmenter_ready.set()


def segmenter():
    if not _segmenter_ready.wait(timeout=180):
        raise HTTPException(503, "outline model is still loading, try again in a moment")
    if _segmenter is None:
        raise HTTPException(500, f"outline model failed to load: {_segmenter_error}")
    return _segmenter


def _encode(photo_id: str) -> None:
    seg = segmenter()
    if not seg.has_image(photo_id):
        rgb = np.asarray(Image.open(UPLOADS / f"{photo_id}.jpg").convert("RGB"))
        seg.set_image(photo_id, rgb)


threading.Thread(target=_load_segmenter, daemon=True).start()  # load in background at startup


class ClimbIn(BaseModel):
    name: str = Field(default="", max_length=200)
    grade: str = Field(default="", max_length=20)
    holds: list[HoldIn] = Field(default_factory=list, max_length=500)


def _save_photo(img: Image.Image) -> dict:
    img = ImageOps.exif_transpose(img).convert("RGB")  # phone photos are often stored sideways
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    photo_id = uuid.uuid4().hex[:12]
    img.save(UPLOADS / f"{photo_id}.jpg", quality=90)
    return {"id": photo_id, "width": img.width, "height": img.height, "url": f"/photos/{photo_id}.jpg"}


def _check_id(photo_id: str) -> None:
    if not ID_RE.match(photo_id) or not (UPLOADS / f"{photo_id}.jpg").exists():
        raise HTTPException(404, "photo not found")


@app.post("/api/photos")
async def upload_photo(file: UploadFile = File(...)) -> dict:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "photo too large (max 30 MB)")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(400, "not an image file (use JPEG, PNG or HEIC)")
    return _save_photo(img)


@app.get("/api/samples")
def list_samples() -> list[dict]:
    """Route photos from the downloaded dataset, for testing without a gym."""
    out = []
    for d in SAMPLE_DIRS:
        labels = _sample_labels(d)
        for p in sorted(d.glob("*.jpg")):
            out.append({"name": f"{d.name}/{p.name}", "label": labels.get(p.name, p.name)})
    return out


def _sample_labels(folder: Path) -> dict:
    """{file: "Yellow route"} from the folder's sources.json, if it has one."""
    src = folder / "sources.json"
    if not src.exists():
        return {}
    routes = json.loads(src.read_text()).get("routes", [])
    return {r["file"]: f'{r["color"].capitalize()} route' for r in routes}


def _sample_path(folder: str, name: str) -> Path:
    match = [d / name for d in SAMPLE_DIRS if d.name == folder]
    if not match or not re.match(r"^[\w-]+\.jpg$", name) or not match[0].exists():
        raise HTTPException(404, "sample not found")
    return match[0]


@app.post("/api/samples/{folder}/{name}")
def use_sample(folder: str, name: str) -> dict:
    """Copy a dataset photo into uploads so it can be marked like any user photo.
    The climb name starts as the route's color, e.g. "Yellow route"."""
    path = _sample_path(folder, name)
    photo = _save_photo(Image.open(path))
    label = _sample_labels(path.parent).get(name)
    if label:
        (CLIMBS / f'{photo["id"]}.json').write_text(json.dumps(
            {"photo_id": photo["id"], "name": label, "grade": "", "holds": []}, indent=1))
    return photo


@app.get("/api/samples/{folder}/{name}/thumb")
def sample_thumb(folder: str, name: str) -> Response:
    return Response(_thumbnail(_sample_path(folder, name)), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=86400"})


@app.get("/api/photos")
def list_photos() -> list[dict]:
    out = []
    for p in sorted(UPLOADS.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True):
        climb = CLIMBS / f"{p.stem}.json"
        meta = json.loads(climb.read_text()) if climb.exists() else {}
        out.append({"id": p.stem, "url": f"/photos/{p.name}", "thumb": f"/photos/{p.stem}/thumb.jpg",
                    "name": meta.get("name", ""), "holds": len(meta.get("holds", []))})
    return out


def _thumbnail(src: Path) -> bytes:
    img = Image.open(src)
    img.draft("RGB", (480, 480))  # fast JPEG downscale while decoding
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((480, 480))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return buf.getvalue()


@app.get("/photos/{photo_id}/thumb.jpg")
def photo_thumb(photo_id: str) -> Response:
    _check_id(photo_id)
    return Response(_thumbnail(UPLOADS / f"{photo_id}.jpg"), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=86400"})


@app.get("/api/photos/{photo_id}")
def get_photo(photo_id: str) -> dict:
    _check_id(photo_id)
    with Image.open(UPLOADS / f"{photo_id}.jpg") as img:
        w, h = img.size
    climb = CLIMBS / f"{photo_id}.json"
    saved = json.loads(climb.read_text()) if climb.exists() else {"name": "", "grade": "", "holds": []}
    return {"id": photo_id, "width": w, "height": h, "url": f"/photos/{photo_id}.jpg", "climb": saved}


@app.put("/api/photos/{photo_id}/climb")
def save_climb(photo_id: str, climb: ClimbIn) -> dict:
    _check_id(photo_id)
    roles = [h.role for h in climb.holds]
    warnings = []
    if roles and not 1 <= roles.count("start") <= 2:
        warnings.append("a climb usually has 1 or 2 start holds")
    if roles and roles.count("finish") == 0:
        warnings.append("no finish hold marked yet")
    record = {"photo_id": photo_id, "saved_at": datetime.now(timezone.utc).isoformat(),
              "name": climb.name, "grade": climb.grade, "holds": [h.model_dump() for h in climb.holds]}
    (CLIMBS / f"{photo_id}.json").write_text(json.dumps(record, indent=1))
    return {"ok": True, "holds": len(climb.holds), "warnings": warnings}


@app.post("/api/photos/{photo_id}/prepare")
def prepare_photo(photo_id: str) -> dict:
    """Encode the photo for click-to-outline (called when the editor opens)."""
    _check_id(photo_id)
    _encode(photo_id)
    return {"ok": True}


@app.post("/api/photos/{photo_id}/outline")
def outline(photo_id: str, click: Click) -> dict:
    """Outline candidates for the hold under a click, best guess first."""
    _check_id(photo_id)
    _encode(photo_id)  # no-op if already encoded
    cands = segmenter().outline(photo_id, click.x, click.y)
    if not cands:
        raise HTTPException(422, "couldn't find a hold there")
    return {"candidates": cands}


class AutoSelectIn(BaseModel):
    name: str = Field(max_length=200)


def _color_in_name(name: str) -> str | None:
    """'Yellow route' -> 'yellow'; also finds the color inside longer names ('My red one')."""
    n = name.lower()
    whole = normalize_color(n)
    if whole:
        return whole
    for c in sorted(list(REFERENCE_LAB) + list(ALIASES), key=len, reverse=True):  # longest first
        if re.search(rf"\b{re.escape(c)}\b", n):
            return normalize_color(c)
    return None


@app.post("/api/photos/{photo_id}/autoselect")
def autoselect(photo_id: str, body: AutoSelectIn) -> dict:
    """Find every hold of the route's color (from its name). Takes ~5 s on an M1 Pro."""
    _check_id(photo_id)
    color = _color_in_name(body.name)
    if color is None:
        raise HTTPException(422, "put the route's hold color in its name, e.g. \"Yellow route\" "
                                 f"(known colors: {', '.join(sorted(REFERENCE_LAB))})")
    _encode(photo_id)
    rgb = np.asarray(Image.open(UPLOADS / f"{photo_id}.jpg").convert("RGB"))
    seg = segmenter()
    shapes = seg.find_all(photo_id, grid=80, point_filter=color_point_filter(rgb, color))
    chosen = select_route(rgb, shapes, color)
    holds = [{"x": shapes[i]["x"], "y": shapes[i]["y"], "polygon": shapes[i]["polygon"], "role": "hold"}
             for i in chosen]
    # Detect start and finish: from the gym's tape marks when visible, otherwise the
    # highest hold is the finish and the lowest big hold(s) the start.
    for h, role in zip(holds, guess_from_polygons(holds, rgb)):
        h["role"] = role
    return {"color": color, "holds": holds, "shapes_found": len(shapes)}


class LookalikesIn(BaseModel):
    keep: list[list[tuple[int, int]]] = Field(max_length=500)      # auto-selected holds still kept
    deleted: list[list[tuple[int, int]]] = Field(max_length=100)   # auto-selected holds the user deleted


@app.post("/api/photos/{photo_id}/lookalikes")
def find_lookalikes(photo_id: str, body: LookalikesIn) -> dict:
    """Which kept holds look like the deleted ones (probably the same other route)."""
    _check_id(photo_id)
    rgb = np.asarray(Image.open(UPLOADS / f"{photo_id}.jpg").convert("RGB"))
    return {"remove": lookalikes(rgb, body.keep, body.deleted)}


@app.get("/api/status")
def status() -> dict:
    return {"model_ready": _segmenter is not None, "model_error": _segmenter_error}


@app.get("/photos/{name}")
def photo_file(name: str) -> FileResponse:
    photo_id = name.removesuffix(".jpg")
    _check_id(photo_id)
    return FileResponse(UPLOADS / f"{photo_id}.jpg")


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
