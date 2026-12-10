import hashlib
import urllib.request
from pathlib import Path

BASE_URL = "https://" + "zenodo" + ".org/records/10203108/files/"

M5_FILES = {
    "calendar.csv": "3ffeab2991b0c8e861d008b39ea4c95c",
    "sales_train_evaluation.csv": "b806dfc9f30a745102b708c09951f6aa",
    "sell_prices.csv": "08c591caa99e55daf3e0ccac913f7c85",
}


def md5_checksum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_m5_dataset(raw_dir: Path = Path("data/raw")) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname, expected_md5 in M5_FILES.items():
        dest = raw_dir / fname
        if dest.exists() and md5_checksum(dest) == expected_md5:
            print(f"[OK] {fname} already verified (MD5: {expected_md5})")
            continue
        url = f"{BASE_URL}{fname}?download=1"
        print(f"[DOWNLOADING] {fname} - ...")
        urllib.request.urlretrieve(url, dest)
        actual_md5 = md5_checksum(dest)
        if actual_md5 != expected_md5:
            raise ValueError(f"MD5 mismatch for {fname}: got {actual_md5}, expected {expected_md5}")
        print(f"[VERIFIED] {fname} ({dest.stat().st_size / (1024**2):.2f} MB)")


if __name__ == "__main__":
    fetch_m5_dataset()
