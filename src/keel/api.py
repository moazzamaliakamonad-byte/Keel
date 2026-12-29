import httpx
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from keel.models import Settings


def fetch_questions(settings: Settings) -> list[dict]:
    """Fetch all 20 Unit 4 GAIA Level 1 validation tasks."""
    response = httpx.get(f"{settings.scoring_api_base}/questions", timeout=30.0)
    response.raise_for_status()
    return response.json()

GAIA_DATASET_REPO = "gaia-benchmark/GAIA"


def download_attachment(settings: Settings, task_id: str, file_name: str) -> Path:
    """Download a task attachment via the scoring API, falling back to GAIA on 404."""
    attachments_dir = settings.data_dir / "attachments"
    attachments_dir.mkdir(parents=True, exist_ok=True)
    dest = attachments_dir / Path(file_name).name

    if dest.exists():
        return dest

    response = httpx.get(
        f"{settings.scoring_api_base}/files/{task_id}",
        timeout=30.0,
        follow_redirects=True,
    )
    if response.status_code == 200:
        dest.write_bytes(response.content)
        return dest

    if response.status_code != 404:
        response.raise_for_status()

    if not settings.hf_token:
        raise ValueError(
            f"Scoring API returned 404 for {task_id} and HF_TOKEN is not set "
            f"for fallback download from {GAIA_DATASET_REPO}."
        )

    cached_path = hf_hub_download(
        repo_id=GAIA_DATASET_REPO,
        repo_type="dataset",
        filename=f"2023/validation/{file_name}",
        token=settings.hf_token,
    )
    shutil.copy2(cached_path, dest)
    return dest
def fetch_random_question(settings: Settings) -> dict:
    """Fetch one random task for low-quota smoke testing."""
    response = httpx.get(f"{settings.scoring_api_base}/random-question", timeout=30.0)
    response.raise_for_status()
    return response.json()

def submit_answers(settings: Settings, answers: list[dict]) -> dict:
    """Submit finalized answers to the scoring API and return the aggregate result."""
    if not settings.hf_username or not settings.agent_code_url:
        raise ValueError(
            "HF_USERNAME and AGENT_CODE_URL must be set before submitting."
        )

    payload = {
        "username": settings.hf_username,
        "agent_code": settings.agent_code_url,
        "answers": answers,
    }
    response = httpx.post(
        f"{settings.scoring_api_base}/submit",
        json=payload,
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()