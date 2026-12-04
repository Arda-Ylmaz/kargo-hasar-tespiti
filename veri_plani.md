# H1 — Veri Planı (kontrol listesi)

## Hedef sınıflar (YOLO): 0 koli · 1 ezik · 2 yirtik · 3 islak

## A) Seçilen hazır veri setleri (Roboflow Universe — 02.12.2026'da incelendi)
| Rol | Veri seti | Görsel | Sınıflar → bizdeki karşılığı | Lisans | Not |
|---|---|---|---|---|---|
| **Ana** | [SpecialTopic – Parcel Damage Detection (Parcel, Tear, Wet)](https://universe.roboflow.com/specialtopic-hezjg/parcel-damage-detection-parcel-tear-wet) | 913 | parcel→koli, Tear→yirtik, Wet→islak | CC BY 4.0 | Çokgen (segmentasyon) etiketli; ≥50 ıslak görsel; yayınlanmış sürüm YOK → Fork gerekli |
| **Ezik** | [box (box-hifkq)](https://universe.roboflow.com/box-o72vj/box-hifkq) | 9.875 | box→koli, dent→ezik | CC BY 4.0 | Depo üstten çekim; `dent` içeren yalnızca **47** görsel var → hepsi `kargo-hasar`'a klonlandı; hole/open/object/0–3 atılacak |
| **Ek** | [ThanhNgan – BOX](https://universe.roboflow.com/thanhngan-v4nnb/box-qz4ro) | 204 | BOX→koli, Dent→ezik, Tear→yirtik, Wet→islak | CC BY 4.0 | 4 sınıfın hepsi var; bazı görseller artırılmış/gri bloklu → elle ayıkla; Normal atılacak |
| **Ezik+** | [YOLO – Dataset_puncture_1](https://universe.roboflow.com/yolo-mt4jy/dataset_puncture_1) | 442 | parcel→koli, crushed→ezik, Tear/tear/ripped→yirtik, Wet→islak | CC BY 4.0 | Çokgen; ≥50 crushed; ana setle aynı stil → Fork (`kargo-ezik-set`) |
| Yedek | [CSC649 – Damage Parcel](https://universe.roboflow.com/csc649-w35fl/damage-parcel) | 300 | Parcel, Tear, Wet | ? | Lisans sayfada görünmedi |

**Bonus:** Ana setteki yırtık/ıslak **çokgen maskeleri**, H3'te bizim eşikleme maskemizin
piksel düzeyinde doğruluğunu (IoU) ölçmek için "gerçek cevap" olarak kullanılabilir.

## Roboflow durumu (02.12.2026)
| Proje | Tür | Görsel | Sınıflar |
|---|---|---|---|
| `kargo-ana-set` (Fork) | Örnek Bölümleme | 913 | parcel, Tear, Wet |
| `kargo-ezik-set` (Fork) | Örnek Bölümleme | 442 | parcel, crushed, Tear, tear/ripped, Wet, Hole/hole, shrunken-corner |
| `kargo-hasar` (Clone: 47 dent + 204 ThanhNgan) | Nesne Algılama | 251 | box, dent, Dent, hole, open, Normal, Tear, Wet |

**İndirilenler (`veri/ham/`):**
- `kargo-ana-set.v1i.yolov8` (76 MB, auto-orient + fit 1024): 913 görsel · nesne: Tear 1641, parcel 1112, Wet 743 ·
  görsel: parcel 802, Tear 586, **Wet 238** · koli etiketsiz hasarlı görsel 108 · boş etiket 3 · 2 noktalı bozuk çokgen var (kodda atılacak)

- `kargo-ezik-set.v1i.yolov8` (42 MB): 442 görsel (375/49/18), hepsi çokgen · nesne: hole 692, **crushed 225**, tear-ripped 91,
  Tear 88, Hole 56, parcel 44, Wet 8, shrunken-corner 7 · görsel: **crushed 187**, parcel yalnızca 43 · **koli etiketsiz hasarlı görsel 399**
- `kargo-hasar.v1i.yolov8` (18 MB): 251 görsel (176/51/24), hepsi **kutu** (çokgen yok) · nesne: Tear 135, box 84, Normal 66,
  hole 66, dent 49, Dent 43, Wet 27, open 9 · görsel: Tear 95, Normal 62, **dent+Dent 89**, box 47, Wet 18 ·
  koli (box/Normal) etiketsiz hasarlı görsel **142** · boş etiket yok
- **Toplam koli etiketsiz hasarlı görsel ≈ 108 + 399 + 142 = ~650**
- ✅ **Karar (02.12.2026): yarı otomatik etiketleme.**

**Birleşik küme (`veri/birlesik/`, `python src/birlestir.py`, tohum 42):** 1.606 okundu → 100 kopya ayıklandı
(kümeler arası 81 ortak fotoğraf) → **894 eğitime hazır** (617/182/95) + **612 `koli_eksik/`** (437/119/56) ·
`cokgen/` = 1.105 çokgen etiket dosyası (H3 referansı) · ayrıntı: `veri/birlesik/dagilim.md`
- ⚠️ Ezik görüntülerinin çoğu (227/275) `koli_eksik/` içinde → ezik başarısı yarı otomatik etiketlemeye bağlı.
- ✅ **Temizlik (04.12.2026, `src/goruntu_kontrol.py`):** 2 yapay siyah bloklu görüntü (biri ekran görüntüsü arayüz şeridi),
  3 tuz-biber gürültülü görüntü (`veri/elle_elenenler.txt`, gözle doğrulandı). Beklenen "gri bloklu" görüntü bulunmadı.
- ⚠️ **Sahne sızıntısı bulundu ve çözüldü:** ezik kümesindeki `01GPE…` görüntülerinden 233'ü aynı depo kamerasının
  aynı paleti çektiği kareler (ezik görüntülerinin ~146'sı). dHash (Hamming ≤ 8) ile 32 sahne grubu → **grup bazlı bölme**.
  Güncel: 1.501 görüntü = 892 etiketi tam (595/198/99) + 609 `koli_eksik/` (455/103/51); bölümler arası benzer çift: 0.
  Etiketi tam kümede train'de yalnızca 18 ezik görüntüsü var → ezik için yarı otomatik etiketleme şart.
- ⚠️ Koli etiketsiz görseller yakın çekim DEĞİL (depo CCTV, beyaz fonlu stok foto) → "koli = tüm görüntü" varsayımı geçersiz.
  ✅ Çözüm: yarı otomatik etiketleme (1. eğitim koliyi önerir → `src/oneri_kontrol.py` ile elle kontrol).

**Sınıf eşleme (birleştirme kodunda):** parcel/box/BOX/Normal → koli · dent/Dent/crushed → ezik ·
Tear/tear/ripped → yirtik · Wet → islak · hole/Hole/open/shrunken-corner/object/0–3 → AT.
Yakın çekim hasar fotoğraflarındaki (ör. `sobek-*`) eksik koli etiketleri de yarı otomatik etiketlemeyle tamamlanıyor.

## Adımlar (uygulanan yol)
> İlk plan tüm kümeleri Roboflow'da tek projede birleştirmekti; bunun yerine kümeler ayrı ayrı
> indirilip birleştirme Python koduyla yapıldı (sınıf eşleme, kopya ayıklama ve bölme kodda tekrarlanabilir).
- [x] Roboflow hesabı
- [x] 3 proje hazırlandı (`kargo-ana-set`, `kargo-ezik-set` Fork; `kargo-hasar` Clone) — A bölümü tablosu
- [x] YOLOv8 biçiminde indirildi (Auto-Orient, 1024 içine sığdır, artırma yok) → `veri/ham/`
- [x] Sınıf eşleme + çokgen→kutu + kopya ayıklama → `src/birlestir.py`
- [x] Bozuk görüntü ayıklama + sahne grupları → `src/goruntu_kontrol.py`
- [x] Grup bazlı tabakalı bölme %70/%20/%10 (tohum 42)
- [ ] 609 `koli_eksik/` görüntünün koli kutuları: öneriler hazır, elle kontrol sürüyor
- [x] Sınıf başına örnek sayıları (aşağıda, tüm 1.501 görüntü; koli sayısı yalnızca etiketi tam kümeden)

| Sınıf | Görsel sayısı | Etiket (nesne) sayısı |
|---|---|---|
| koli | 890 (+609 görüntü kontrol bekliyor) | 1.237 (+ onaylanacak kutular) |
| ezik | 275 | 316 |
| yirtik | 689 | 1.793 |
| islak | 247 | 757 |

## B) Islak sınıfı — KENDİ ÇEKİM YOK (02.12.2026 kararı), açık kaynaklardan ayıklanacak
| Kaynak | Islak | Not |
|---|---|---|
| Ana set (SpecialTopic) | ≥50 | Çokgen maske → H3 referansı |
| ThanhNgan – BOX | var | Bozuk/gri bloklu olanları at |
| [abdul-rahman – package damage detection](https://universe.roboflow.com/abdul-rahman-auf-azhar/package-damage-detection-rf5t2) | var (359 görselin bir kısmı) | Koli etiketi YOK → koli kutularını elle ekle; lisansı kontrol et |
| [CSC649 – Damage Parcel](https://universe.roboflow.com/csc649-w35fl/damage-parcel) | var | Lisans belirsiz → lisans yoksa KULLANMA |

- [x] Islak görüntüler ana set + ThanhNgan + Dataset_puncture_1'den alındı (abdul-rahman ve CSC649 kullanılmadı)
- [ ] Koli etiketi eksik görsellere `koli` kutusu ekle (eksik etiket = model koliyi arka plan sanar) → yarı otomatik etiketleme sürüyor
- [x] Hedef: en az ~150 ıslak görsel (sınıf dengesi için) → 247 görsel
- [ ] H3 kalibrasyonu: ana setteki çokgenlerden gerçek oran = ıslak çokgen alanı / koli çokgen alanı
- [x] Hocaya bildir: öneri formundaki "kendi çekilen ~50 ıslak fotoğraf" maddesi değişti (1. hafta raporunun Sorunlar bölümünde soruldu)

## Kaynakçaya eklenecek (CC BY 4.0 atıf zorunlu)
- SpecialTopic, "Parcel Damage Detection (Parcel, Tear, Wet) Dataset," Roboflow Universe, 2026.
- box, "box Dataset," Roboflow Universe.
- ThanhNgan, "BOX Dataset," Roboflow Universe, 2026.
- YOLO, "Dataset_puncture_1 Dataset," Roboflow Universe. (⚠️ öneri formu v2 kaynakçasında yok → final raporda ekle)
