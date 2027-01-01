import base64
import io
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from gradio_client import Client, handle_file
from PIL import Image

load_dotenv()

app = FastAPI(title="Saaj Cutout & Try-On Proxy", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

POOF_API_KEY = os.getenv("POOF_API_KEY", "").strip()
POOF_ENDPOINT = os.getenv("POOF_ENDPOINT", "https://api.poof.bg/v1/remove")
HF_TOKEN = os.getenv("HF_TOKEN", "").strip() or None
IDM_VTON_SPACE = os.getenv("IDM_VTON_SPACE", "yisol/IDM-VTON")

ASSETS_DIR = Path(__file__).parent / "assets"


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


def _run_idm_vton(client: Client, person_path: str, garment_path: str, description: str) -> str:
    """Call yisol/IDM-VTON Gradio Space and return the local output image path."""
    result = client.predict(
        dict={"background": handle_file(person_path), "layers": [], "composite": None},
        garm_img=handle_file(garment_path),
        garment_des=description,
        is_checked=True,
        is_checked_crop=False,
        denoise_steps=30,
        seed=42,
        api_name="/tryon",
    )
    return result[0]


@app.post("/tryon")
def tryon_outfit(
    gender: str = Form("male"),
    upper: UploadFile = File(...),
    lower: Optional[UploadFile] = File(None),
    upper_desc: str = Form("shirt"),
    lower_desc: str = Form("trousers"),
):
    base_name = "female_base.png" if gender.strip().lower().startswith("f") else "male_base.png"
    base_path = ASSETS_DIR / base_name
    if not base_path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Missing base mannequin asset: assets/{base_name}",
        )

    upper_bytes = upper.file.read()
    lower_bytes = lower.file.read() if lower is not None else None
    if not upper_bytes:
        raise HTTPException(status_code=400, detail="Upper garment image is required.")

    try:
        client = Client(IDM_VTON_SPACE, hf_token=HF_TOKEN)
        with tempfile.TemporaryDirectory() as tmpdir:
            upper_path = os.path.join(tmpdir, "upper.png")
            with open(upper_path, "wb") as f:
                f.write(upper_bytes)

            # Pass 1: Fit upper garment onto base mannequin
            current_person = _run_idm_vton(client, str(base_path), upper_path, upper_desc)

            # Pass 2 (optional): Fit lower garment onto result of Pass 1
            if lower_bytes:
                lower_path = os.path.join(tmpdir, "lower.png")
                with open(lower_path, "wb") as f:
                    f.write(lower_bytes)
                current_person = _run_idm_vton(client, current_person, lower_path, lower_desc)

            with open(current_person, "rb") as out_f:
                out_bytes = out_f.read()

        return {
            "tryon_png_base64": base64.b64encode(out_bytes).decode("ascii"),
            "provider": "idm-vton",
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Try-on generation failed: {exc}")
