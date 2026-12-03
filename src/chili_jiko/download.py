from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import gdown
import pandas as pd
import requests

from .utils import write_json


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_thread_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})
        _thread_local.session = session
    return _thread_local.session


def _valid_existing(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 128


def _download_one(file_id: str, relative_path: str, destination: Path, retries: int = 4) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _valid_existing(destination):
        return {"file_id": file_id, "relative_path": relative_path, "path": str(destination), "status": "existing", "bytes": destination.stat().st_size, "error": ""}
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    error = ""
    for attempt in range(1, retries + 1):
        temporary = destination.with_name(destination.name + ".part")
        try:
            response = _session().get(url, stream=True, timeout=(20, 180))
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            if destination.suffix.lower() in IMAGE_EXTENSIONS and not (content_type.startswith("image/") or content_type.startswith("application/octet-stream")):
                raise RuntimeError(f"Unexpected content type {content_type!r}")
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
            if temporary.stat().st_size <= 128:
                raise RuntimeError("Downloaded payload is empty or truncated")
            os.replace(temporary, destination)
            return {"file_id": file_id, "relative_path": relative_path, "path": str(destination), "status": "downloaded", "bytes": destination.stat().st_size, "error": ""}
        except Exception as exc:
            error = repr(exc)
            if temporary.exists():
                try:
                    temporary.unlink()
                except OSError:
                    pass
            if attempt < retries:
                time.sleep(min(8, 2 ** (attempt - 1)))
    return {"file_id": file_id, "relative_path": relative_path, "path": str(destination), "status": "failed", "bytes": 0, "error": error}


def download_public_folder(folder_id: str, output_root: Path, manifest_dir: Path, workers: int = 8) -> dict:
    """Download a public Drive folder per file so one inaccessible item cannot abort the dataset."""
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    listed = gdown.download_folder(id=folder_id, output=str(output_root), quiet=True, skip_download=True)
    jobs = []
    for item in listed:
        relative = str(item.path).replace("/", os.sep)
        destination = output_root / relative
        jobs.append((str(item.id), str(item.path), destination))
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_one, file_id, relative, destination): relative for file_id, relative, destination in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            if index % 100 == 0 or record["status"] == "failed":
                print(f"Drive download {index}/{len(jobs)}; latest={record['status']} {record['relative_path']}", flush=True)
    frame = pd.DataFrame(records).sort_values("relative_path")
    frame.to_csv(manifest_dir / "drive_download_manifest.csv", index=False)
    failed = frame[frame.status.eq("failed")]
    image_mask = frame.relative_path.map(lambda value: Path(value).suffix.lower() in IMAGE_EXTENSIONS)
    image_frame = frame[image_mask & ~frame.status.eq("failed")]
    class_counts = image_frame.relative_path.map(lambda value: Path(value).parts[0]).value_counts().sort_index().to_dict()
    summary = {
        "listed_files": int(len(frame)), "available_images": int(len(image_frame)), "failed_files": int(len(failed)),
        "class_counts": {str(key): int(value) for key, value in class_counts.items()},
        "failed": failed[["file_id", "relative_path", "error"]].to_dict(orient="records"),
    }
    write_json(manifest_dir / "drive_download_summary.json", summary)
    return summary
