"""YOLO baseline eğitimi (varsayılan: COCO ön eğitimli YOLO26l, VisDrone, 100 epoch).

    python train_yolo.py              # yarım kaldıysa aynı komut kaldığı yerden devam eder
    python train_yolo.py --batch 8    # GPU belleği yetmezse
"""

from ultralytics import YOLO

from training import parse_args, run

if __name__ == "__main__":
    # Öğrenme ayarları Ultralytics'in varsayılanı. optimizer=auto'nun seçtiği değerler sonuç dosyasına yazılır.
    run(YOLO, parse_args("yolo26l.pt", "yolo_baseline", __doc__.splitlines()[0]))
