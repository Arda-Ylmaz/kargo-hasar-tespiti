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

Ayrıntılı plan: [`proje_detay.md`](proje_detay.md),
[`veri_plani.md`](veri_plani.md)

## Sonuçlar

### H3 — Hasar şiddeti derecesi ✅
Test bölümündeki 87 hasarlı kolide, hesaplanan derece (hafif/orta/ağır) ile çokgen
maskelerden çıkan gerçek derece **%77** uyuştu (hedef ≥ %75). Eşik yöntemi train+valid
üzerinde seçildi: global eşik (T=15) %79,6 · Otsu %67,6 · Otsu testte %64,4.

Kanıt: [`sonuclar/h3/test_global_oranlar.csv`](sonuclar/h3/test_global_oranlar.csv) ve
[`sonuclar/h3/ornekler/`](sonuclar/h3/ornekler/) (ara adım panelleri: kutu → V kanalı → fark → eşik → morfoloji → oran).

### H2 — YOLO tespiti (test mAP@0,5)
| Model | Veri | Yeni test (150) | Eski test (99) | koli | ezik | yırtık | ıslak |
|---|---|---|---|---|---|---|---|
| Eğitim 1 — YOLOv8n | 892 görüntü | 0,431 | 0,470 | 0,903 | 0,105 | 0,396 | 0,321 |
| Eğitim 2a — YOLOv8n | tam veri (1.501) | 0,471 | 0,487 | 0,895 | 0,205 | 0,385 | 0,397 |
| Eğitim 2b — YOLOv8s | tam veri (1.501) | **0,491** | **0,529** | 0,895 | 0,219 | 0,380 | 0,469 |

Sınıf sütunları yeni test kümesine aittir. Hedef (≥ 0,60) henüz tutmadı; en zayıf sınıf
**ezik**: train'deki ezik kutularının çoğu tek bir depo kamerasından, test ezikleri ise yakın
çekim koli fotoğraflarından geliyor (dağılım farkı). Tablo:
[`sonuclar/egitim2/karsilastirma_egitim2.csv`](sonuclar/egitim2/karsilastirma_egitim2.csv)

## Klasör yapısı

```
src/                 Python kodları
  birlestir.py       4 açık kümeyi (3 Roboflow projesi) tek YOLOv8 kümesinde birleştirir
  goruntu_kontrol.py OpenCV kontrolleri: yapay blok tespiti, dHash ile benzer görüntü grupları
  oneri_kontrol.py   1. modelin koli önerilerini elle onaylama/düzeltme aracı (yarı otomatik etiketleme)
  oneri_on_eleme.py  depo kamerası karelerinde kural tabanlı öneri eleme
  oneri_onizleme.py  önerileri kutulu önizleme sayfalarına dizer
  oneri_karar_uygula.py  görsel kontrol kararlarını onay dosyalarına çevirir
  tam_veri_olustur.py    onaylı koli kutularıyla 2. eğitimin tam veri kümesini üretir
  hasar_siddet.py    H3: HSV + eşikleme + morfoloji ile hasar oranı ve derecesi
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
