import os, base64
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

app = FastAPI(title="AI Trading Analyzer API")
ROOT = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=ROOT), name="static")

@app.get("/")
async def home():
    return FileResponse(os.path.join(ROOT, "index.html"))

@app.get("/manifest.webmanifest")
async def manifest():
    return FileResponse(os.path.join(ROOT, "manifest.webmanifest"), media_type="application/manifest+json")

@app.get("/sw.js")
async def service_worker():
    return FileResponse(os.path.join(ROOT, "sw.js"), media_type="application/javascript")

@app.post("/api/analyze-image")
async def analyze_image(
    image: UploadFile = File(...),
    asset: str = Form(""),
    market: str = Form(""),
    timeframe: str = Form(""),
    mode: str = Form("combined"),
    risk: str = Form("Умеренный"),
    indicators: str = Form("{}")
):
    if image.content_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise HTTPException(415, "Поддерживаются только PNG, JPG и WEBP.")
    raw = await image.read()
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(413, "Максимальный размер изображения — 8 МБ.")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(503, "Серверный AI-ключ ещё не настроен.")
    mime = image.content_type
    encoded = base64.b64encode(raw).decode("ascii")
    client = OpenAI(api_key=api_key)
    prompt = f"""Ты аналитический помощник по графикам. Разбери изображение только как вероятностный технический сценарий.
Рынок: {market}; актив: {asset}; таймфрейм: {timeframe}; режим: {mode}; профиль: {risk}; индикаторы: {indicators}.
Структура ответа:
1) Что реально видно на скриншоте и какие данные неразборчивы.
2) Тренд и структура (HH/HL или LH/LL только если подтверждаются).
3) Видимые зоны поддержки/сопротивления — указывай цену только если шкала читаема.
4) Возможные сценарии вверх/вниз и условия подтверждения/отмены.
5) Риски и ограничения анализа.
Не выдумывай цены, индикаторы, свечи или вероятности. Не обещай прибыль. Не давай команду открыть сделку; если данных недостаточно, прямо скажи это."""
    try:
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            input=[{"role":"user","content":[
                {"type":"input_text","text":prompt},
                {"type":"input_image","image_url":f"data:{mime};base64,{encoded}"}
            ]}]
        )
        return {"analysis": response.output_text}
    except Exception as exc:
        raise HTTPException(502, f"Ошибка AI-сервиса: {str(exc)[:250]}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
