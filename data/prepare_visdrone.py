"""VisDrone2019-DET'i indirir ve iki modelin de okuduğu YOLO etiket formatına çevirir.

    python data/prepare_visdrone.py              # train + val + test (yaklaşık 2 GB indirme)
    python data/prepare_visdrone.py --splits val # tek bir bölüm

Tekrar çalıştırmak güvenlidir: yarım kalan indirme kaldığı yerden devam eder.
"""

import argparse
import shutil
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

DATA_DIR = Path(__file__).resolve().parent
BASE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0"

# bölüm: (arşiv adı, beklenen görüntü sayısı)
SPLITS = {
    "train": ("VisDrone2019-DET-train", 6471),
    "val": ("VisDrone2019-DET-val", 548),
    "test": ("VisDrone2019-DET-test-dev", 1610),
}
CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


def convert_annotation(text, img_w, img_h):
    """VisDrone satırlarını (x,y,w,h,score,category,truncation,occlusion) YOLO satırlarına çevirir.

    score=0 satırları, 0 (ignored region) ve 11 (others) kategorileri atılır.
    Görüntüden taşan kutular kırpılır, alanı kalmayanlar ve birebir tekrarlar atılır.
    """
    lines = []
    for row in text.splitlines():
        if not row.strip():
            continue
        x, y, w, h, score, category = (int(v) for v in row.split(",")[:6])
        if score == 0 or not 1 <= category <= len(CLASSES):
            continue
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, img_w), min(y + h, img_h)
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h
        bw, bh = (x2 - x1) / img_w, (y2 - y1) / img_h
        lines.append(f"{category - 1} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return list(dict.fromkeys(lines))


def download(url, dest):
    """Dosyayı indirir; bağlantı koparsa .part dosyasının sonundan devam eder."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
        total = int(r.headers["Content-Length"])

    part = dest.with_name(dest.name + ".part")
    for _ in range(10):
        done = part.stat().st_size if part.exists() else 0
        if done >= total:
            break
        print(f"{dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB")
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(request) as r:
                # Sunucu Range'i yok sayarsa (200) baştan yaz.
                with part.open("ab" if r.status == 206 else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            print(f"Bağlantı koptu, yeniden deneniyor: {e}")
    if not part.exists() or part.stat().st_size != total:
        raise RuntimeError(f"{url} indirilemedi. Komutu tekrar çalıştırırsan kaldığı yerden devam eder.")
    part.rename(dest)


def prepare_split(split, zip_path, out_dir):
    """Bir arşivi images/<split> ve labels/<split> olarak açar, sınıf sayılarını döndürür."""
    images_dir = out_dir / "images" / split
    labels_dir = out_dir / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    counts, max_objects = Counter(), 0
    with zipfile.ZipFile(zip_path) as z:
        members = {n for n in z.namelist() if "__MACOSX" not in n}
        images = sorted(n for n in members if n.endswith(".jpg") and "/images/" in n)
        for name in images:
            target = images_dir / Path(name).name
            info = z.getinfo(name)
            if not target.exists() or target.stat().st_size != info.file_size:
                target.write_bytes(z.read(info))
            annotation = name.replace("/images/", "/annotations/").replace(".jpg", ".txt")
            if annotation not in members:
                raise RuntimeError(f"Etiket dosyası eksik: {annotation}")
            with Image.open(target) as im:
                lines = convert_annotation(z.read(annotation).decode("utf-8-sig"), *im.size)
            (labels_dir / f"{target.stem}.txt").write_text("".join(f"{line}\n" for line in lines))
            counts.update(int(line.split()[0]) for line in lines)
            max_objects = max(max_objects, len(lines))
    return len(images), counts, max_objects


def main():
    parser = argparse.ArgumentParser(description="VisDrone2019-DET indir ve YOLO formatına çevir")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--downloads", type=Path, default=DATA_DIR / "downloads", help="zip dosyalarının klasörü")
    parser.add_argument("--delete-zips", action="store_true", help="dönüştürdükten sonra zip dosyalarını sil")
    args = parser.parse_args()

    for split in args.splits:
        archive, expected = SPLITS[split]
        zip_path = args.downloads / f"{archive}.zip"
        download(f"{BASE_URL}/{archive}.zip", zip_path)
        n_images, counts, max_objects = prepare_split(split, zip_path, DATA_DIR / "VisDrone")
        if n_images != expected:
            raise RuntimeError(f"{split}: {expected} görüntü bekleniyordu, {n_images} bulundu")
        print(f"\n{split}: {n_images} görüntü, {sum(counts.values())} nesne, tek görüntüde en fazla {max_objects}")
        for i, name in enumerate(CLASSES):
            print(f"  {name:<16}{counts[i]:>8}")
        if args.delete_zips:
            zip_path.unlink()


if __name__ == "__main__":
    main()
