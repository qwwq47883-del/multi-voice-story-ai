import os, re, io
from pathlib import Path
import requests
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pydub import AudioSegment

APP_DIR = Path(__file__).parent
OUT_DIR = APP_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Multi Voice Story AI")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


class Dialogue(BaseModel):
    speaker: str
    text: str
    emotion: str = "normal"


class GenerateRequest(BaseModel):
    dialogues: list[Dialogue]
    voices: dict[str, dict]
    model: str = "s3-pro"


def emotion_tag(emotion: str) -> str:
    tags = {
        "normal": "",
        "angry": "[angry] ",
        "sad": "[sad] ",
        "crying": "[crying] ",
        "happy": "[happy] ",
        "excited": "[excited] ",
        "whisper": "[whisper] ",
        "shout": "[shouting] ",
        "soft": "[softly] ",
        "emotional": "[emotional] ",
    }
    return tags.get(emotion, "")


@app.get("/", response_class=HTMLResponse)
def home():
    return (APP_DIR / "static" / "index.html").read_text(encoding="utf-8")


@app.post("/api/clone")
async def clone_voice(
    audio: UploadFile = File(...),
    title: str = Form(...)
):
    api_key = os.getenv("FISH_API_KEY")
    if not api_key:
        raise HTTPException(500, "সার্ভারে Fish Audio API Key সেট করা নেই।")

    if not title.strip():
        raise HTTPException(400, "কণ্ঠের নাম লিখুন।")

    if not audio.filename:
        raise HTTPException(400, "অডিও ফাইল নির্বাচন করুন।")

    content = await audio.read()

    if not content:
        raise HTTPException(400, "অডিও ফাইলটি খালি।")

    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(400, "অডিও ফাইল ২০ MB-এর মধ্যে হতে হবে।")

    try:
        response = requests.post(
            "https://api.fish.audio/model",
            headers={
                "Authorization": f"Bearer {api_key}"
            },
            data={
                "type": "tts",
                "title": title.strip(),
                "train_mode": "fast",
                "visibility": "private"
            },
            files={
                "voices": (
                    audio.filename,
                    content,
                    audio.content_type or "application/octet-stream"
                )
            },
            timeout=300
        )

        if response.status_code not in (200, 201):
            raise HTTPException(
                502,
                "Fish Audio ত্রুটি: " + response.text[:500]
            )

        result = response.json()
        voice_id = result.get("_id") or result.get("id")

        if not voice_id:
            raise HTTPException(
                502,
                "Voice ID পাওয়া যায়নি। Fish Audio-এর উত্তর: "
                + str(result)[:500]
            )

        return {
            "success": True,
            "voice_id": voice_id,
            "title": title.strip(),
            "state": result.get("state", "created"),
            "message": "ভয়েস তৈরি হয়েছে।"
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"ভয়েস তৈরি করা যায়নি: {str(e)}")


@app.post("/api/parse")
def parse_story(payload: dict):
    story = payload.get("story", "")

    if not story.strip():
        raise HTTPException(400, "গল্প লিখুন।")

    lines = []

    for raw in story.splitlines():
        raw = raw.strip()

        if not raw:
            continue

        m = re.match(r"^([^:：]{1,40})[:：]\s*(.+)$", raw)

        if m:
            lines.append({
                "speaker": m.group(1).strip(),
                "text": m.group(2).strip(),
                "emotion": "normal"
            })

    if not lines:
        raise HTTPException(
            400,
            "প্রতিটি সংলাপের শুরুতে চরিত্রের নাম ও কোলন দিন।"
        )

    speakers = list(dict.fromkeys(x["speaker"] for x in lines))

    return {
        "dialogues": lines,
        "speakers": speakers
    }


@app.post("/api/generate")
def generate(req: GenerateRequest):
    api_key = os.getenv("FISH_API_KEY")

    if not api_key:
        raise HTTPException(500, "সার্ভারে FISH_API_KEY সেট করা নেই।")

    if not req.dialogues:
        raise HTTPException(400, "কোনো সংলাপ পাওয়া যায়নি।")

    clips = []

    for idx, d in enumerate(req.dialogues, start=1):
        voice = req.voices.get(d.speaker)

        if not voice or not voice.get("voice_id"):
            raise HTTPException(
                400,
                f"{d.speaker} চরিত্রের Voice ID সেট করা নেই।"
            )

        text = emotion_tag(d.emotion) + d.text

        try:
            response = requests.post(
                "https://api.fish.audio/v1/tts",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "model": req.model,
                },
                json={
                    "text": text,
                    "reference_id": voice["voice_id"],
                    "format": "mp3",
                },
                timeout=180
            )

            if response.status_code != 200:
                raise HTTPException(
                    502,
                    f"Fish Audio ত্রুটি (সংলাপ {idx}): "
                    + response.text[:500]
                )

            clips.append(
                AudioSegment.from_file(
                    io.BytesIO(response.content),
                    format="mp3"
                )
            )

        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                502,
                f"সংলাপ {idx} তৈরি করা যায়নি: {str(e)}"
            )

    final_audio = AudioSegment.empty()

    for i, clip in enumerate(clips):
        if i:
            final_audio += AudioSegment.silent(duration=350)

        final_audio += clip

    out = OUT_DIR / "story_output.mp3"
    final_audio.export(out, format="mp3", bitrate="192k")

    return {
        "audio_url": "/api/download",
        "dialogue_count": len(clips)
    }


@app.get("/api/download")
def download():
    path = OUT_DIR / "story_output.mp3"

    if not path.exists():
        raise HTTPException(404, "এখনো অডিও তৈরি হয়নি।")

    return FileResponse(
        path,
        media_type="audio/mpeg",
        filename="multi_voice_story.mp3"
                           )
