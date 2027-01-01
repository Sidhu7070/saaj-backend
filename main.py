import base64
import io
import os
from typing import Dict

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

load_dotenv()

app = FastAPI(title="Saaj Cutout Proxy", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

POOF_API_KEY = os.getenv("POOF_API_KEY", "").strip()
POOF_ENDPOINT = os.getenv("POOF_ENDPOINT", "https://api.poof.bg/v1/remove")


def compute_anchors(png_bytes: bytes) -> Dict[str, float]:
    """Compute normalized tight bounding-box anchors from alpha channel."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    w, h = img.size
    alpha = img.getchannel("A")
    mask = alpha.point(lambda a: 255 if a > 20 else 0)
    bbox = mask.getbbox()

    if not bbox or w == 0 or h == 0:
        return {
            "top": 0.0,
            "bottom": 1.0,
            "left": 0.0,
            "right": 1.0,
            "width_ratio": 1.0,
            "height_ratio": 1.0,
        }

    left, top, right, bottom = bbox
    return {
        "top": round(top / h, 4),
        "bottom": round(bottom / h, 4),
        "left": round(left / w, 4),
        "right": round(right / w, 4),
        "width_ratio": round((right - left) / w, 4),
        "height_ratio": round((bottom - top) / h, 4),
    }


@app.get("/healthz")
def healthz():
    return {"status": "ok", "service": "saaj-cutout-proxy"}


@app.post("/cutout")
async def cutout_garment(file: UploadFile = File(...)):
    if not POOF_API_KEY:
        raise HTTPException(status_code=503, detail="POOF_API_KEY is not configured on the server.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    if len(raw_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large. Compress before upload.")

    headers = {"x-api-key": POOF_API_KEY}
    files = {"file": (file.filename or "garment.jpg", raw_bytes, file.content_type or "image/jpeg")}

    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(POOF_ENDPOINT, headers=headers, files=files)
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Upstream cutout model timed out.")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream network error: {exc}")

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=f"Upstream API error: {resp.text[:300]}")

    png_bytes = resp.content
    anchors = compute_anchors(png_bytes)

    return {
        "cutout_png_base64": base64.b64encode(png_bytes).decode("ascii"),
        "anchors": anchors,
        "provider": "poof-bg",
    }