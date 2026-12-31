# Kargo Fotoğraflarından Hasar Türü Tespiti ve Hasar Şiddeti Derecelendirmesi

YZM209 Sayısal Görüntü İşleme — dönem projesi (2026-2027 Güz) · Arda Yılmaz

Taşıma sırasında ezilen, yırtılan veya ıslanan kolilerin fotoğrafından **hasar türünü tespit
etmek** ve hasarlı alanın koli yüzeyine oranına göre hasarı **hafif / orta / ağır** olarak
derecelendirmek.

## Yöntem

```
Fotoğraf → YOLOv8 (koli, ezik, yırtık, ıslak kutuları)
         → hasar kutusu HSV'ye → Gauss filtresi → global eşikleme (T = 30) → morfoloji (açma/kapama)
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
Temizlenmiş etiketlerle test bölümündeki 70 hasarlı kolide, hesaplanan derece (hafif/orta/ağır)
ile çokgen maskelerden çıkan gerçek derece **%80** uyuştu (hedef ≥ %75). Eşik yöntemi
train+valid üzerinde seçildi (global eşik T=30 %80,6 · Otsu %73,3); test sonucuna göre ayar yapılmadı.

> Eski %77 sonucu, veri kümesindeki 238 sahte "koli" kutusuyla (hasar kutusuyla çakışan küçük
> kutular, 128 görüntü) ölçülmüştü; bu kutular silindi (`src/sahte_koli_temizle.py`), bölme korundu.

**Uçtan uca** (YOLO tahmin kutularıyla: fotoğraf → tespit → şiddet): test uyumu **%57,1**
(70 hasarlı koli; hataların çoğu hasar kaçırma ve oran sapması).

Kanıt: [`sonuclar/h3/test_global_oranlar.csv`](sonuclar/h3/test_global_oranlar.csv),
[`sonuclar/h3/ornekler/`](sonuclar/h3/ornekler/),
[`sonuclar/uctan_uca/test_uctan_uca.csv`](sonuclar/uctan_uca/test_uctan_uca.csv).
Final raporu ek ölçümleri: [`sonuclar/h3/`](sonuclar/h3/), [`sonuclar/h2/`](sonuclar/h2/);
şekiller: [`sonuclar/rapor_sekilleri/`](sonuclar/rapor_sekilleri/).

### H2 — YOLO tespiti (temiz test, 150 görüntü, mAP@0,5)
| Model | Ayar | Test mAP@0,5 | koli | ezik | yırtık | ıslak | Valid mAP@0,5 | Valid uçtan uca |
|---|---|---|---|---|---|---|---|---|
| Eğitim 2b — YOLOv8s | eski (sahte koli içeren) etiket, 640 px | 0,495 | 0,912 | 0,219 | 0,380 | 0,469 | 0,501 | %64,5 |
| **Eğitim 3a — YOLOv8s** | temiz etiket, 640 px | **0,491** | 0,934 | 0,195 | 0,385 | 0,448 | 0,490 | %63,1 |
| Eğitim 3b — YOLOv8s | temiz + ezik dengeleme, 960 px | 0,482 | 0,930 | 0,214 | 0,375 | 0,410 | 0,466 | %66,7 |

Model **valid**'de seçildi: farklar küçük olduğundan temiz etiketle eğitilen **3a** kullanılıyor
(`src/tahmin_akisi.py`, `src/arayuz.py`). Kontrollü deney: temizlik yalnızca koli AP'sini artırdı,
ezik dengeleme + 960 px hasar sınıflarını değiştirmedi. Hedef (≥ 0,60) tutmadı. En olası neden
farklı sahnelerden ezik örneğinin azlığı: train'deki eziklerin %82'si tek bir depo kamerasından. Kaynağa göre
ölçüm bu nedeni kanıtlamaya yetmedi (valid + test'te yalnızca 7 depo eziği var).
Önceki eğitimler (eski etiketli test): Eğitim 1 0,431 · Eğitim 2a 0,471.
Tablolar: [`sonuclar/egitim3/karsilastirma_egitim3.csv`](sonuclar/egitim3/karsilastirma_egitim3.csv),
[`sonuclar/egitim3/valid_secim.csv`](sonuclar/egitim3/valid_secim.csv),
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
  sahte_koli_temizle.py  hasar kutusuyla çakışan sahte koli etiketlerini siler (bölme korunur)
  ezik_dengele.py        3b eğitimi için ezik dengeleme listesi (depo kareleri azaltılır, yakın çekimler çoğaltılır)
  hasar_siddet.py    H3: HSV + eşikleme + morfoloji ile hasar oranı ve derecesi
  tahmin_akisi.py    uçtan uca akış: YOLO tespiti + hasar şiddeti (tek fotoğraf / test değerlendirmesi)
  arayuz.py          H4: Tkinter arayüzü (hesap yapmaz, tahmin_akisi'ni çağırır)
  ek_olcumler.py     final raporu ölçümleri: maske IoU, temel yöntemler, ablasyon, ezik analizi
  rapor_sekilleri.py final raporu şekillerini üretir
veri/ham/            Roboflow'dan indirilen kümeler (depoda yok)
veri/birlesik/       birlestir.py çıktısı (depoda yalnızca dagilim.md var)
veri/elle_elenenler.txt  gözle doğrulanıp elenen görüntüler
colab/               Colab (GPU) eğitim not defterleri
test_gorselleri/     Deneme görüntüleri
```

## Nasıl çalıştırılır (arayüz)

```bash
pip install -r requirements.txt
python src/arayuz.py
```

**Fotoğraf Seç** ile bir kargo fotoğrafı seçin. Solda kutular, türler ve hasar maskesi çizilmiş görsel; sağda kolinin genel derecesi ve hasar tablosu (tür, güven, hasar oranı %, derece) görünür. Tablodan bir satır seçip **Ara adımları göster**'e basınca o hasar kutusu için V kanalı → Gauss → |V − V_ref| → eşik maskesi → açma + kapama adımları yan yana açılır.

**Model ağırlığı** (YOLOv8s, 4 sınıf, ~22 MB) depoda değil, [v1.0 sürümündedir](https://github.com/Arda-Ylmaz/kargo-hasar-tespiti/releases/tag/v1.0).
[`best.pt`](https://github.com/Arda-Ylmaz/kargo-hasar-tespiti/releases/download/v1.0/best.pt) dosyasını indirip şu klasöre koyun (klasör yoksa oluşturun):

```
veri/sonuc_egitim3/egitimler/egitim3a_v8s_temiz/weights/best.pt
```

Tek fotoğrafı komut satırından işlemek için: `python src/tahmin_akisi.py --resim fotograf.jpg`

| Arayüz | Ara adımlar |
|---|---|
| ![arayüz](sonuclar/h4/arayuz_orta.png) | ![ara adımlar](sonuclar/h4/ara_adimlar_orta.png) |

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
