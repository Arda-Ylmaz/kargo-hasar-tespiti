# Kargo Fotoğraflarından Hasar Türü Tespiti ve Hasar Şiddeti Derecelendirmesi

YZM209 Sayısal Görüntü İşleme — dönem projesi (2026-2027 Güz) · Arda Yılmaz

Taşıma sırasında ezilen, yırtılan veya ıslanan kolilerin fotoğrafından **hasar türünü tespit
etmek** ve hasarlı alanın koli yüzeyine oranına göre hasarı **hafif / orta / ağır** olarak
derecelendirmek.

## Yöntem

```
Fotoğraf → YOLOv8 (koli, ezik, yırtık, ıslak kutuları)
         → hasar kutusu HSV'ye → Gauss filtresi → Otsu eşikleme → morfoloji (açma/kapama)
         → oran = hasarlı piksel / koli alanı → hafif (<%10) · orta (%10–30) · ağır (>%30)
```

- **Tespit:** YOLOv8 nesne tespiti (transfer öğrenme). Görüntü sınıflandırma modeli kullanılmaz.
- **Şiddet:** Öğrenen bir model değil; klasik görüntü işleme + eşik kuralı.

## Hedefler

| # | Hedef | Başarı ölçütü |
|---|---|---|
| H1 | Veri kümesinin hazırlanması (açık veri kümelerinin birleştirilmesi, train/val/test) | Etiketli ve bölünmüş veri |
| H2 | YOLO ile koli ve hasar türü tespiti | Test mAP@0,5 ≥ 0,60 |
| H3 | HSV + eşikleme + morfoloji ile şiddet derecesi | 20 elle derecelenmiş görüntüde ≥ %75 uyum |
| H4 | Basit arayüz | Çalışan prototip |

İlerleme: [`ilerleme_gunlugu.md`](ilerleme_gunlugu.md) · Ayrıntılı plan: [`proje_detay.md`](proje_detay.md),
[`veri_plani.md`](veri_plani.md)

## Klasör yapısı

```
src/                 Python kodları
  birlestir.py       4 açık kümeyi (3 Roboflow projesi) tek YOLOv8 kümesinde birleştirir
  goruntu_kontrol.py OpenCV kontrolleri: yapay blok tespiti, dHash ile benzer görüntü grupları
  oneri_kontrol.py   1. modelin koli önerilerini elle onaylama/düzeltme aracı (yarı otomatik etiketleme)
veri/ham/            Roboflow'dan indirilen kümeler (depoda yok)
veri/birlesik/       birlestir.py çıktısı (depoda yalnızca dagilim.md var)
veri/elle_elenenler.txt  gözle doğrulanıp elenen görüntüler
colab/               Colab (GPU) eğitim not defterleri
test_gorselleri/     Deneme görüntüleri
```

## Çalıştırma

```bash
pip install -r requirements.txt
python src/birlestir.py      # veri/ham/ → veri/birlesik/ (+ dagilim.md)
```

## Veri kümeleri (CC BY 4.0)

Görüntüler boyutları nedeniyle depoya konmadı. Roboflow Universe'ten YOLOv8 biçiminde
(Auto-Orient, 1024×1024 içine sığdır, artırma yok) indirilip `veri/ham/` altına açılır:

- SpecialTopic, "Parcel Damage Detection (Parcel, Tear, Wet)" — https://universe.roboflow.com/specialtopic-hezjg/parcel-damage-detection-parcel-tear-wet
- YOLO, "Dataset_puncture_1" — https://universe.roboflow.com/yolo-mt4jy/dataset_puncture_1
- box, "box Dataset" (yalnızca ezik içeren görüntüler) — https://universe.roboflow.com/box-o72vj/box-hifkq
- ThanhNgan, "BOX Dataset" — https://universe.roboflow.com/thanhngan-v4nnb/box-qz4ro
