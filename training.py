"""train_yolo.py ve train_rtdetr.py'nin ortak akışı: eğit, test bölümünde ölç, sonucu yaz.

İki model de aynı veri, epoch, görüntü boyutu, batch ve ölçüm koduyla çalışsın diye tek yerde durur.
Aynı komut tekrar çalıştırıldığında:
  - checkpoint yoksa eğitim baştan başlar,
  - yarım kalmış checkpoint varsa kaldığı epoch'tan devam eder,
  - eğitim bitmişse yalnızca test ölçümü yapılır.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics.utils.patches import torch_load

ROOT = Path(__file__).resolve().parent


def parse_args(model, name, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", default=model, help="COCO ön eğitimli .pt ya da rastgele ağırlık için .yaml")
    parser.add_argument("--data", default=str(ROOT / "data" / "visdrone.yaml"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, help="varsayılan 16, devam ederken checkpoint'teki değer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fraction", type=float, default=1.0, help="eğitim verisinin kullanılacak oranı")
    parser.add_argument("--no-amp", action="store_true", help="kayıp NaN olursa karma hassasiyeti kapat")
    parser.add_argument("--device", help="örnek: 0, cpu (boşsa otomatik)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path, default=ROOT / "runs", help="Colab'da Drive klasörü verilir")
    parser.add_argument("--name", default=name, help="yeni bir deneme için farklı bir ad ver")
    return parser.parse_args()


def find_checkpoint(run_dir):
    """(checkpoint, bitti_mi) döndürür. last.pt yazılırken bağlantı koptuysa best.pt'ye düşer."""
    for name in ("last.pt", "best.pt"):
        path = run_dir / "weights" / name
        if not path.exists():
            continue
        try:
            epoch = torch_load(path, map_location="cpu")["epoch"]
        except Exception as e:  # yarım yazılmış dosya farklı hata türleri üretebiliyor
            print(f"{path} okunamadı ({type(e).__name__}), varsa best.pt denenecek.")
            continue
        return path, epoch == -1  # Ultralytics biten eğitimin epoch değerini -1 yapar
    return None, False


class RunLog:
    """Ayarları ve her oturumun süre/bellek ölçümünü run_dir/run_log.json dosyasında tutar.

    Her epoch'ta yazıldığı için Colab bağlantısı kopsa da önceki oturumların ölçümü kaybolmaz.
    """

    def __init__(self, run_dir, resume):
        self.path = run_dir / "run_log.json"
        self.data = {"settings": {}, "sessions": []}
        if resume and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def on_train_start(self, trainer):
        a = trainer.args
        keys = ("epochs", "imgsz", "batch", "nbs", "seed", "fraction", "amp", "optimizer", "lr0", "weight_decay")
        self.data["settings"] = {k: getattr(a, k) for k in keys}
        cuda = trainer.device.type == "cuda"
        self.data["sessions"].append(
            {
                "device": torch.cuda.get_device_name(trainer.device) if cuda else "cpu",
                "epochs": 0,
                "seconds": 0.0,
                "peak_gpu_gb": None,
            }
        )

    def on_model_save(self, trainer):
        self.data["settings"]["batch"] = trainer.batch_size  # bellek yetmezse Ultralytics ilk epoch'ta küçültür
        session = self.data["sessions"][-1]
        session["epochs"] = trainer.epoch - trainer.start_epoch + 1
        session["seconds"] = round(time.time() - trainer.train_time_start, 1)
        if trainer.device.type == "cuda":
            session["peak_gpu_gb"] = round(torch.cuda.max_memory_reserved(trainer.device) / 1024**3, 2)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        tmp.replace(self.path)


def evaluate(model, args, run_dir, batch):
    """Eğitimde ve model seçiminde kullanılmayan test bölümünde ölçer."""
    metrics = model.val(
        data=args.data,
        split="test",
        imgsz=args.imgsz,
        batch=batch,
        device=args.device,
        workers=args.workers,
        max_det=300,  # RT-DETR'nin 300 sorgusu var, YOLO'ya da aynı üst sınır uygulanır
        project=str(run_dir),
        name="test",
        exist_ok=True,
    )
    box = metrics.box
    return {
        "mAP50-95": round(float(box.map), 4),
        "mAP50": round(float(box.map50), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class_mAP50-95": {metrics.names[int(c)]: round(float(ap), 4) for c, ap in zip(box.ap_class_index, box.ap)},
    }


def run(model_class, args, **hyperparameters):
    """model_class (YOLO ya da RTDETR) ile eğitir, ölçer ve results/<name>.json dosyasını yazar."""
    run_dir = args.project.resolve() / args.name
    checkpoint, finished = find_checkpoint(run_dir)
    log = RunLog(run_dir, resume=checkpoint is not None)

    if finished:
        print(f"{run_dir} eğitimi tamamlanmış, yalnızca test ölçümü yapılacak.")
    else:
        model = model_class(checkpoint or args.model)
        model.add_callback("on_train_start", log.on_train_start)
        model.add_callback("on_model_save", log.on_model_save)
        common = {"data": args.data, "device": args.device, "workers": args.workers}
        if checkpoint:
            print(f"Eğitim {checkpoint} dosyasından devam ediyor. Epoch ve öğrenme ayarları checkpoint'ten gelir.")
            if args.batch:
                common["batch"] = args.batch
            model.train(resume=True, save_dir=str(run_dir), **common)
        else:
            model.train(
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch or 16,
                seed=args.seed,
                fraction=args.fraction,
                amp=not args.no_amp,
                project=str(args.project.resolve()),
                name=args.name,
                exist_ok=True,  # checkpoint yoksa klasörde korunacak bir eğitim de yoktur
                **common,
                **hyperparameters,
            )

    settings, sessions = log.data["settings"], log.data["sessions"]
    args.imgsz = settings.get("imgsz", args.imgsz)
    weights = run_dir / "weights" / "best.pt"
    model = model_class(weights)
    epochs_run = sum(s["epochs"] for s in sessions)
    seconds = sum(s["seconds"] for s in sessions)
    peaks = [s["peak_gpu_gb"] for s in sessions if s["peak_gpu_gb"] is not None]
    result = {
        "model": Path(model.model.yaml["yaml_file"]).stem,
        "data": Path(args.data).name,
        "settings": settings,
        "params_m": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2),
        "weights_mb": round(weights.stat().st_size / 1e6, 1),
        "epochs_run": epochs_run,
        "train_hours": round(seconds / 3600, 3),
        "minutes_per_epoch": round(seconds / 60 / epochs_run, 2) if epochs_run else None,
        "train_peak_gpu_gb": max(peaks, default=None),
        "devices": sorted({s["device"] for s in sessions}),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "test": evaluate(model, args, run_dir, settings.get("batch", 16)),
    }

    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    for out in (run_dir / "result.json", ROOT / "results" / f"{args.name}.json"):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Sonuç yazıldı: {out}")
