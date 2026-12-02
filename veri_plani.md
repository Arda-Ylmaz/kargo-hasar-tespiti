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
- [ ] ThanhNgan gri bloklu/bozuk görüntüleri: piksel okuma gerektirir → OpenCV kurulunca ayıklanacak.
- ⚠️ Koli etiketsiz görseller yakın çekim DEĞİL (depo CCTV, beyaz fonlu stok foto) → "koli = tüm görüntü" varsayımı geçersiz.
  Karar gerekli: elle koli etiketleme / yarı otomatik etiketleme (önce ana setle eğit, koliyi model önersin, kontrol et).

**Sınıf eşleme (birleştirme kodunda):** parcel/box/BOX/Normal → koli · dent/Dent/crushed → ezik ·
Tear/tear/ripped → yirtik · Wet → islak · hole/Hole/open/shrunken-corner/object/0–3 → AT.
**Dikkat:** Yakın çekim hasar fotoğraflarında (ör. `sobek-*`) koli etiketi yok → birleştirmede karar verilecek
(seçenek: koli = tüm görüntü).

## Adımlar (öğrenci Roboflow'da yapar)
- [x] Roboflow hesabı
- [ ] Yeni boş proje: `kargo-hasar` (Object Detection), sınıflar: koli, ezik, yirtik, islak
- [ ] Ana set: aç → Images → tümünü seç → **Clone Images** → `kargo-hasar`
- [ ] Ezik seti: Images'ta `class:dent` filtrele → ~300–400 görsel seç → Clone → `kargo-hasar`
- [ ] Ek set: aynı şekilde, bozuk/gri bloklu görselleri atla
- [ ] Classes sayfasında birleştir/yeniden adlandır (parcel/BOX/box→koli, Tear→yirtik, Wet→islak, dent/Dent→ezik); gereksizleri sil
- [ ] Kendi fotoğraflarını yükle ve etiketle (B bölümü)
- [ ] Generate Version: Train/Valid/Test %70/%20/%10, Resize 640, augmentation şimdilik YOK
- [ ] Export → **YOLOv8** → zip indir → klasöre koy (`veri/` altına açacağız)
- [ ] Sınıf başına örnek sayılarını buraya yaz

| Sınıf | Görsel sayısı | Etiket sayısı |
|---|---|---|
| koli | | |
| ezik | | |
| yirtik | | |
| islak | | |

## B) Islak sınıfı — KENDİ ÇEKİM YOK (02.12.2026 kararı), açık kaynaklardan ayıklanacak
| Kaynak | Islak | Not |
|---|---|---|
| Ana set (SpecialTopic) | ≥50 | Çokgen maske → H3 referansı |
| ThanhNgan – BOX | var | Bozuk/gri bloklu olanları at |
| [abdul-rahman – package damage detection](https://universe.roboflow.com/abdul-rahman-auf-azhar/package-damage-detection-rf5t2) | var (359 görselin bir kısmı) | Koli etiketi YOK → koli kutularını elle ekle; lisansı kontrol et |
| [CSC649 – Damage Parcel](https://universe.roboflow.com/csc649-w35fl/damage-parcel) | var | Lisans belirsiz → lisans yoksa KULLANMA |

- [ ] Her kaynakta `class:Wet` filtrele, net ıslak lekesi olanları seç (bulanık/şüpheli olanları at)
- [ ] Koli etiketi eksik görsellere `koli` kutusu ekle (eksik etiket = model koliyi arka plan sanar)
- [ ] Hedef: en az ~150 ıslak görsel (sınıf dengesi için)
- [ ] H3 kalibrasyonu: ana setteki çokgenlerden gerçek oran = ıslak çokgen alanı / koli çokgen alanı
- [ ] Hocaya bildir: öneri formundaki "kendi çekilen ~50 ıslak fotoğraf" maddesi değişti (1. hafta raporunun Sorunlar bölümünde soruldu)

## Kaynakçaya eklenecek (CC BY 4.0 atıf zorunlu)
- SpecialTopic, "Parcel Damage Detection (Parcel, Tear, Wet) Dataset," Roboflow Universe, 2026.
- box, "box Dataset," Roboflow Universe.
- ThanhNgan, "BOX Dataset," Roboflow Universe, 2026.
