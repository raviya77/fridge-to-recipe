import os
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class IngredientCount(BaseModel):
    name: str
    count: int


class ScanResult(BaseModel):
    items: list[str]
    count: int
    ingredient_counts: list[IngredientCount]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/scan", response_model=ScanResult)
async def scan(file: UploadFile = File(...)):
    image_bytes = await file.read()

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=[
            types.Part.from_bytes(
                data=image_bytes, mime_type=file.content_type or "image/jpeg"
            ),
            "List ONLY visible food items using short lowercase names. No appliances or counters. Provide the total count and the count of each ingredient.",
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ScanResult,
        ),
    )

    return ScanResult.model_validate_json(response.text)
