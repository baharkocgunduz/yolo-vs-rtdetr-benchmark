# YOLO vs. RT-DETR Benchmark 🚀

> **YOLO'dan RT-DETR'ye: Real-Time Detection'da Yeni Nesli Test Ediyorum**

🚧 **Durum: Aktif Geliştirme Aşamasında (Work in Progress)**  
Bu repo, gerçek zamanlı nesne tespitinde (real-time object detection) CNN tabanlı **YOLO** ile hibrit Transformer tabanlı **RT-DETR** mimarilerini **aynı veri seti üzerinde** sıfırdan eğitip kıyasladığım 4 haftalık açık kaynak benchmark sürecini içerir. Kodlar, eğitim çıktıları ve test sonuçları süreç ilerledikçe bu repoya eklenecektir.

---

## 📖 Medium Yazı Serisi

Deney sürecini, mimari farkları ve elde edilen gerçek sonuçları adım adım Medium'da paylaşıyorum:

1. ✅ **Bölüm 1:** [Neden RT-DETR? YOLO'nun En Ciddi Rakibini Tanıyorum]([https://medium.com/@bahar_/neden-rt-detr-yolonun-en-ciddi-rakibini-tan%C4%B1yorum-41660138a544?sharedUserId=bahar_])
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

## 🗂️ Planlanan Repo Yapısı

```text
yolo-vs-rtdetr-benchmark/
├── data/              # Aynı veri setinin her iki model için ortak kullanımı
├── train_yolo.py      # YOLO baseline eğitim scripti
├── train_rtdetr.py    # RT-DETR eğitim scripti
├── benchmark.py       # FPS, mAP, model boyutu ve export süresi karşılaştırması
├── export/            # ONNX / TensorRT export denemeleri
├── results/           # Benchmark grafikleri ve karşılaştırma tabloları
└── README.md
