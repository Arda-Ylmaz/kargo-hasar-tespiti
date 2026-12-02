# İlerleme Günlüğü

> Her çalışma sonunda bir satır ekle. `rapor [hafta]` komutu buradan beslenir.
> Durum: Tamamlandı / Devam ediyor / Ertelendi

| Tarih | Yapılan İş | Hedef | Durum | Kanıt (commit, görsel, sonuç) |
|---|---|---|---|---|
| 02.12.2026 | Öneri formu v2: filtreleme adımı, H1/H3 netleştirme | H1, H3 | Tamamlandı | `..._H00_v2.docx` |
| 02.12.2026 | Açık veri kümeleri incelendi, 3 küme seçildi (CC BY 4.0) | H1 | Tamamlandı | `veri_plani.md`, Roboflow linkleri |
| 02.12.2026 | Ezik için ek kaynak + sınıf eşleme planı | H1 | Tamamlandı | `veri_plani.md` |
| 02.12.2026 | Roboflow: 3 proje (ana, ezik, kargo-hasar) hazırlanıp YOLOv8 olarak indirildi (1.606 görsel) | H1 | Tamamlandı | `veri/ham/` |
| 02.12.2026 | Birleştirme kodu: sınıf eşleme, çokgen→kutu, 100 kopya ayıklama, tabakalı %70/20/10 bölme → 894 eğitime hazır + 612 koli_eksik görüntü | H1 | Tamamlandı | `src/birlestir.py`, `veri/birlesik/dagilim.md` |
| 02.12.2026 | Eksik koli etiketleri: yarı otomatik etiketleme kararı (ilk eğitimden sonra) | H1, H2 | Devam ediyor | `veri_plani.md` |
| 02.12.2026 | Islak sınıfı için açık kaynaklar tarandı (4 kaynak); kendi çekim iptal | H1 | Tamamlandı | `veri_plani.md` B bölümü |
| 02.12.2026 | GitHub deposu açıldı, ilk commit gönderildi | H1–H4 | Tamamlandı | github.com/Arda-Ylmaz/kargo-hasar-tespiti |

## Rapor geçmişi
- **1. Hafta** (30.11–06.12.2026): Hafta 1 raporu hazırlandı — genel ilerleme %10, planın biraz gerisinde

## Gelecek Hafta Planı (1. hafta raporundaki — 2. haftada hesabı verilecek)
| # | Planlanan Çalışma | Hedef | Beklenen Çıktı |
|---|---|---|---|
| 1 | Veri kümelerinin birleştirilmesi, sınıf eşleme, ayıklama, %70/%20/%10 bölme | H1 | YOLOv8 veri kümesi + sınıf dağılım tablosu |
| 2 | Islak görüntülerin seçilip ayıklanması, eksik koli etiketlerinin eklenmesi | H1, H3 | Tam etiketli ıslak alt kümesi |
| 3 | Ultralytics kurulumu + YOLOv8 ilk deneme eğitimi | H2 | Eğitim betiği + ilk mAP@0,5 |
| 4 | GitHub deposunun açılması | H1–H4 | Depo bağlantısı |

## Nerede kaldık? (02.12.2026)
- ✅ Veri hazır: `veri/birlesik/` → 894 eğitime hazır + 612 `koli_eksik/` görüntü
- ✅ GitHub deposu açıldı
- ⏸️ Paket kurulumu (ultralytics, opencv-python, numpy) bekletiliyor. Ekran kartı yok →
  uzun eğitimler Google Colab'da yapılacak.
- ⏭️ Sıradaki adımlar:
  1. Paket kurulumu + Colab hazırlığı
  2. 1. eğitim (894 görüntü) → `koli_eksik/` için koli önerileri → elle kontrol (yarı otomatik etiketleme)
  3. 2. eğitim (tüm veri) → H2: test mAP@0,5 ≥ 0,60
  4. Gri bloklu bozuk görüntülerin OpenCV ile ayıklanması
