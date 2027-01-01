import io
import time
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import ollama

MODEL = "qwen3.5:4b"
MAX_SIDE = 512

PROMPT = (
    "List ONLY visible food items, one short name per line. "
    "No notes, no parentheses, no appliances or counters."
)

app = FastAPI(title="Fridge-to-Recipe Dev API")

# Allow any local frontend (React, HTML, mobile emulator) in dev mode
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def prepare_image(raw_bytes: bytes) -> bytes:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def parse_items(text: str) -> list[str]:
    seen = set()
    items = []
    for line in text.splitlines():
        item = line.split("(")[0].split("—")[0].strip(" \t-•*,.").lower()
        if not item or item in seen or len(item.split()) > 3:
            continue
        seen.add(item)
        items.append(item)
    return items


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL, "mode": "dev"}


@app.post("/scan")
async def scan(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        img_bytes = prepare_image(raw)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    t0 = time.perf_counter()
    res = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT, "images": [img_bytes]}],
        think=False,
        keep_alive="10m",
        options={
            "temperature": 0.0,
            "repeat_penalty": 1.15,
            "num_predict": 50,
            "num_ctx": 1024,
        },
    )
    items = parse_items(res["message"]["content"])
    return {
        "items": items,
        "count": len(items),
        "latency_s": round(time.perf_counter() - t0, 2),
        "raw": res["message"]["content"].strip(),
    }
