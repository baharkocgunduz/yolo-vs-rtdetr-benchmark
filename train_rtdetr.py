"""RT-DETR eğitimi (varsayılan: COCO ön eğitimli RT-DETR-l, VisDrone, 100 epoch).

    python train_rtdetr.py            # yarım kaldıysa aynı komut kaldığı yerden devam eder
    python train_rtdetr.py --batch 8  # GPU belleği yetmezse
"""

from ultralytics import RTDETR

from training import parse_args, run

# RT-DETR'nin resmi ayarları: AdamW, lr 1e-4, weight decay 1e-4, toplam batch 16.
# https://github.com/lyuwenyu/RT-DETR/blob/main/rtdetr_paddle/configs/rtdetr/_base_/optimizer_6x.yml
# Ultralytics'in optimizer=auto seçimi 100 epoch'ta lr 0.01 ile MuSGD olurdu; o ayar YOLO için düşünülmüş.
HYPERPARAMETERS = {
    "optimizer": "AdamW",
    "lr0": 1e-4,
    "weight_decay": 1e-4,
    "momentum": 0.9,  # AdamW'de beta1
    "warmup_bias_lr": 0.0,  # varsayılan 0.1, AdamW için çok yüksek
    "nbs": 16,  # batch 8'e düşerse gradyanlar 16'ya kadar biriktirilir
}

if __name__ == "__main__":
    run(RTDETR, parse_args("rtdetr-l.pt", "rtdetr", __doc__.splitlines()[0]), **HYPERPARAMETERS)
