# download_bge_m3.py

from pathlib import Path
from modelscope import snapshot_download


MODEL_ID = "BAAI/bge-m3"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "bge-m3"


def download_model() -> str:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = snapshot_download(
        model_id=MODEL_ID,
        local_dir=str(MODEL_DIR),
    )

    return model_path


if __name__ == "__main__":
    path = download_model()
    print(f"BGE-M3 下载完成：{path}")