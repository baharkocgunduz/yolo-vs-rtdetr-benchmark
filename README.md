# YOLO vs. RT-DETR Benchmark 🚀

> **YOLO'dan RT-DETR'ye: Real-Time Detection'da Yeni Nesli Test Ediyorum**

🚧 **Durum: Aktif Geliştirme Aşamasında (Work in Progress)**  
Bu repo, gerçek zamanlı nesne tespitinde (real-time object detection) CNN tabanlı **YOLO** ile hibrit Transformer tabanlı **RT-DETR** mimarilerini **aynı veri seti üzerinde** sıfırdan eğitip kıyasladığım 4 haftalık açık kaynak benchmark sürecini içerir. Kodlar, eğitim çıktıları ve test sonuçları süreç ilerledikçe bu repoya eklenecektir.

---

## 📖 Medium Yazı Serisi

Deney sürecini, mimari farkları ve elde edilen gerçek sonuçları adım adım Medium'da paylaşıyorum:

1. ✅ **Bölüm 1:** [Neden RT-DETR? YOLO'nun En Ciddi Rakibini Tanıyorum](https://medium.com/@bahar_/neden-rt-detr-yolonun-en-ciddi-rakibini-tan%C4%B1yorum-41660138a544)
2. ⏳ **Bölüm 2:** Aynı Veri Setinde YOLO vs RT-DETR: Eğitim Sürecinde Neler Farklı? *(Yakında)*
3. ⏳ **Bölüm 3:** Benchmark Sonuçları: Hangi Model Ne Zaman Kazanıyor? *(Yakında)*
4. ⏳ **Bölüm 4 (Opsiyonel):** Tracker'larla Entegrasyon: RT-DETR + ByteTrack Denemesi *(Yakında)*

---

## 🎯 Projenin Amacı

Makalelerdeki hazır tablolara bakmak yerine, her iki modeli aynı koşullar altında uçtan uca test ederek şu sorulara pratik yanıtlar aramak:
* Aynı veri setinde eğitim süreci, hiperparametre hassasiyeti ve yakınsama farkları neler?
* **FPS**, **mAP**, **model boyutu** ve **ONNX / TensorRT export süreleri** açısından hangi model nerede öne çıkıyor?
* Nesne takibi (tracking) senaryolarında (ör. **ByteTrack**) RT-DETR pratikte nasıl performans veriyor?

---

## 🗂️ Repo Yapısı

```text
yolo-vs-rtdetr-benchmark/
├── data/
│   ├── prepare_visdrone.py   # ✅ Veri setini indirir ve YOLO formatına çevirir
│   └── visdrone.yaml         # ✅ İki modelin ortak veri tanımı
├── colab_train.ipynb         # ✅ İki eğitimi Colab'da çalıştıran not defteri
├── training.py               # ✅ Ortak akış: eğit, test bölümünde ölç, sonucu yaz
├── train_yolo.py             # ✅ YOLO26l eğitim scripti
├── train_rtdetr.py           # ✅ RT-DETR-l eğitim scripti
├── benchmark.py              # ⏳ FPS, mAP, model boyutu ve export süresi karşılaştırması (Hafta 3)
├── export/                   # ⏳ ONNX / TensorRT export denemeleri (Hafta 3)
├── results/                  # Ölçüm dosyaları, grafikler ve tablolar
└── README.md
```

---

## 🚁 Veri Seti: VisDrone2019-DET

Drone görüntülerinden oluşan, 10 sınıflı, küçük ve kalabalık nesneler içeren bir veri seti. NMS'li ve NMS'siz yaklaşımların farkını görmek için kalabalık sahneler özellikle ilgi çekici.

| Bölüm | Görüntü | Nesne | Tek görüntüde en fazla | Kullanım |
|---|---:|---:|---:|---|
| train | 6.471 | 343.200 | 902 | Eğitim |
| val | 548 | 38.759 | 317 | En iyi epoch'un seçimi |
| test (test-dev) | 1.610 | 75.102 | 461 | Raporlanan sonuçlar |

VisDrone'un "ignored region" ve "others" etiketleri eğitime ve ölçüme dahil edilmez. Veri setinin sahibi [VisDrone ekibidir](https://github.com/VisDrone/VisDrone-Dataset), görüntüler bu repoda dağıtılmaz.

---

## 🚀 Çalıştırma

### Colab

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baharkocgunduz/yolo-vs-rtdetr-benchmark/blob/main/colab_train.ipynb)

Checkpoint'ler Google Drive'a yazılır. Oturum kapanırsa hücreleri yeniden çalıştırmak yeterlidir, eğitim kaldığı epoch'tan devam eder.

### Kendi bilgisayarın (NVIDIA GPU)

```bash
pip install -r requirements.txt
python data/prepare_visdrone.py   # yaklaşık 2 GB indirir
python train_yolo.py
python train_rtdetr.py
```

Yarım kalan eğitim aynı komutla devam eder. GPU belleği yetmezse `--batch 8` eklenebilir. Yeni bir deneme için `--name` ile farklı bir ad verilmelidir.

Eğitim bitince test bölümündeki mAP değerleri, eğitim süresi, en yüksek GPU belleği ve kullanılan ayarlar `results/` klasörüne yazılır.

---

## ⚙️ Eğitim Ayarları

| Ayar | YOLO26l | RT-DETR-l |
|---|---|---|
| Parametre (COCO modeli) | 26,3M | 33,0M |
| Başlangıç ağırlığı | COCO ön eğitimli | COCO ön eğitimli |
| Epoch / görüntü boyutu / batch | 100 / 640 / 16 | 100 / 640 / 16 |
| Optimizer | Ultralytics `auto` | AdamW, lr 1e-4, weight decay 1e-4 |
| Görüntü başına en fazla tespit | 300 | 300 |

Veri, epoch, görüntü boyutu, batch ve ölçüm kodu iki modelde aynı. Öğrenme ayarları ise bilerek farklı: YOLO kendi kütüphanesinin varsayılanlarıyla, RT-DETR [resmi ayarlarındaki](https://github.com/lyuwenyu/RT-DETR/blob/main/rtdetr_paddle/configs/rtdetr/_base_/optimizer_6x.yml) optimizer, öğrenme oranı ve weight decay ile eğitilir. Rastgele ağırlıkla başlamak için `--model yolo26l.yaml` ya da `--model rtdetr-l.yaml` verilebilir.

---

## 📊 Sonuçlar

⏳ Eğitimler tamamlandığında buraya eklenecek.
