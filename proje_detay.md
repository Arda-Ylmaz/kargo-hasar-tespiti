# Proje Detayı

> Şablon 1'den (teslim edilen öneri formu) doldurulan kısımlar hazır.
> `[DOLDUR]` yazan yerler senin tamamlaman için.

## 1. Künye
- **Ders:** Sayısal Görüntü İşleme (kod: YZM209 — v2'de düzeltildi; teslim sistemindeki kodla teyit et)
- **Öğretim üyesi:** Doç. Dr. Muammer Türkoğlu · **Dönem:** 2026-2027 Güz · Bireysel
- **Başlık:** Kargo Fotoğraflarından Hasar Türü Tespiti ve Hasar Şiddeti Derecelendirmesi
- **Öneri teslimi:** 23.11.2026

## 2. Problem ve Amaç
Taşımada ezilen, yırtılan veya ıslanan kolilerin hasarına teslim anında göz kararıyla
karar veriliyor. Amaç: telefon fotoğrafından hasar türünü tespit edip, hasarlı alanın
koli yüzeyine oranına göre hasarı **hafif / orta / ağır** olarak derecelendirmek.

## 3. Yöntem (Pipeline)
| Adım | İşlem | Ders konusu |
|---|---|---|
| 1 | YOLO ile koli + hasar kutuları (ezik, yırtık, ıslak) | Derin öğrenmeye giriş (nesne tespiti) |
| 2 | Hasar kutusunu kırp, HSV'ye çevir (ıslak → V kanalı koyu) | Renk uzayları |
| 3 | Gürültü azaltma (Gauss/medyan) — v2'de forma eklendi | Filtreleme, komşuluk |
| 4 | Eşikleme (global / Otsu) → ikili maske | Eşikleme |
| 5 | Açma (gürültü sil) + kapama (parçaları birleştir) | Morfolojik işlemler |
| 6 | Oran = hasarlı piksel / koli alanı → derece | Kural tabanlı karar |

**Şiddet eşikleri:** <%10 hafif · %10–30 orta · >%30 ağır

## 4. Hedefler (numaralar SABİT)
| # | Hedef | Başarı ölçütü | Hafta |
|---|---|---|---|
| H1 | Veri kümesi (açık veri; ıslak dahil — kendi çekim İPTAL, hocaya soruldu), etiketleme, train/val/test | Etiketli ve bölünmüş veri | 1 |
| H2 | YOLO ile koli + hasar türü tespiti | Test mAP@0,5 ≥ 0,60 | 2–3 |
| H3 | HSV + eşikleme + morfoloji ile şiddet derecesi | 20 elle derecelenmiş görüntüde ≥ %75 uyum | 4–5 |
| H4 | Basit arayüz (kutu, tür, derece gösterimi) | Çalışan prototip | 6 |

## 5. Hocanın Beklentileri ve Kısıtlar
- **Sınıflandırma modeli KESİNLİKLE olmayacak.** (Hocanın sözlü notu)
  - ✅ Hoca teyit etti: YOLO (nesne tespiti, tür etiketleriyle birlikte) sınıflandırma
    sayılmaz, kullanılabilir. Şiddet derecesi eşik kuralıyla hesaplanır; öğrenen bir
    sınıflandırıcı yoktur. Şablon 1'deki H2 hedefi değişmeden geçerli.
- Haftalık ilerleme raporu (Şablon 2), 1–2 sayfa, kanıtlı (GitHub commit, ekran görüntüsü).
- [DOLDUR — final sunum süresi, rapor formatı, değerlendirme kriterleri] → hocaya sorulacak

## 6. Açık Konular / Riskler
- Ezik renk değil şekil bozulması → HSV eşiklemesi zayıf kalabilir; tür bazlı maske stratejisi.
- Otsu bimodal histogram varsayar; kutu tamamen hasarlı/sağlamsa yanılır.
- Koli kutusu arka plan içerir → oran yaklaşık; bunu sunumda baştan söyle.
- %10 / %30 eşiklerinin gerekçesi → 20 test görüntüsüyle kalibrasyon.
- Kendi ıslak çekimi yok → özgünlük 3. madde zayıfladı; yerine "çok kaynaklı birleştirilmiş veri + çokgen maskelerle piksel düzeyi doğrulama" vurgulanacak.
- H3 kalibrasyonu: ana setteki çokgen maskelerden gerçek hasar oranı hesaplanır.
- Açık veri kümeleri (Roboflow Universe, CC BY 4.0): SpecialTopic "Parcel Damage Detection (Parcel, Tear, Wet)",
  YOLO "Dataset_puncture_1", box "box Dataset" (yalnızca ezik), ThanhNgan "BOX Dataset" — bağlantılar `README.md`'de.

## 7. H4 Ek Özellikleri (öğrenci kararı 04.12.2026 — hocaya sorulacak)
| Özellik | İçerik | Not |
|---|---|---|
| Hasar kanıt raporu (PDF) | İşaretli fotoğraf, hasar türleri, oran, derece, rapor no, tarih + **QR kod** (rapor bilgileri) + uyarı notu ("ön değerlendirmedir, resmi ekspertiz değildir") | Görünür SHA-256 parmak izi yok (öğrenci tercihi) |
| Teslim öncesi / sonrası karşılaştırma | Gönderici ve alıcı fotoğrafları ayrı ayrı analiz edilir, raporda yan yana: "gönderimde %0 → teslimde %23" | Özgünlük katkısı (uygulama düzeyinde) |
| Barkod / takip no okuma | Etiketteki barkod OpenCV ile okunur; iki fotoğrafın aynı koli olduğunu bağlar | Okunamazsa elle giriş |
| ~~Şikâyet metni taslağı~~ | — | Şimdilik çıkarıldı (04.12.2026) |

Hocaya sorulacak: kanıt raporu + teslim öncesi/sonrası karşılaştırma (barkod okuma karşılaştırmanın parçası).
