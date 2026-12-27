"""Serve the built dashboard and the API together on localhost."""
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.main import app

DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/{page:path}", include_in_schema=False)
def dashboard(page: str):
    if page.startswith(("api/", "health/")):
        raise HTTPException(status_code=404)
    return FileResponse(DIST / "index.html")
