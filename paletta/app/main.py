"""Paletta web app.   uvicorn app.main:app --reload   →   http://127.0.0.1:8000"""
from __future__ import annotations

import base64
import io
import sys
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paletta.kmeans import extract_palette  # noqa: E402

app = FastAPI(title="Paletta", version="1.0.0")


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/samples/{name}")
def sample(name: str):
    path = ROOT / "samples" / Path(name).name
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path)


@app.post("/api/palette")
async def palette(file: UploadFile = File(...), k: int = Form(6)):
    if not 2 <= k <= 12:
        raise HTTPException(400, "k must be between 2 and 12")
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "not an image") from None
    img.thumbnail((640, 640))            # bound the work; palettes don't need full resolution
    t0 = time.perf_counter()
    res = extract_palette(np.array(img), k)
    buf = io.BytesIO()
    Image.fromarray(res["recolored"]).save(buf, "PNG")
    return {
        "palette": res["palette"],
        "iterations": res["iterations"],
        "history": res["history"],
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "recolored": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
    }
