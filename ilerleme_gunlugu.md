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
| 04.12.2026 | Ortam kurulumu: OpenCV 5.1, NumPy 2.5, PyTorch 2.15 (CPU), Ultralytics 8.4; YOLOv8n hazır ağırlıkları indirildi, örnek tahmin ~83 ms | H2 | Tamamlandı | `requirements.txt` |
| 04.12.2026 | OpenCV ile veri temizliği: yapay siyah blok tespiti (2), tuz-biber gürültülü görüntüler (3, gözle), dHash + Hamming ile benzer görüntü grupları (32 grup, en büyüğü aynı depo kamerasından 233 kare) → grup bazlı bölme, bölümler arası benzer çift 0 | H1 | Tamamlandı | `src/goruntu_kontrol.py`, `veri/birlesik/dagilim.md` |
| 04.12.2026 | Colab hazırlığı: veri zip'i (120,6 MB) + 1. eğitim not defteri (eğitim, test mAP, koli önerileri); hücreler yerelde küçük veriyle test edildi | H2 | Tamamlandı | `colab/egitim1_koli_onerisi.ipynb` |
| 04.12.2026 | Colab (NVIDIA L4) 1. eğitim: YOLOv8n, 892 görüntü, 30 tur, ~2 dk. Test mAP@0,5 = 0,470 (koli 0,886 · yırtık 0,494 · ıslak 0,279 · ezik 0,222); valid ≈ test → ezber/sızıntı yok. Koli önerileri: 603/609 görüntüde en az bir öneri (güven ≥ 0,5) | H1, H2 | Tamamlandı | Drive `kargo-hasar/egitimler/egitim1_koli_onerisi/` (best.pt, results.png) |
| 04.12.2026 | Öneri kontrol aracı: OpenCV penceresi (onayla / sağ tık sil / sürükleyip çiz / geri al), şüpheli görüntüler önce, kaldığı yerden devam, IoU ile kabul oranı özeti; pencere açmadan birim testleri yapıldı | H1 | Tamamlandı | `src/oneri_kontrol.py` |

## Rapor geçmişi
- **1. Hafta** (30.11–06.12.2026): Hafta 1 raporu 04.12.2026'da son hâline getirildi — genel %25 (H1 %90, H3 %10). Öğrenci kararı: rapora yalnızca H1 (veri) işleri yazıldı; kurulum, 1. eğitim ve kontrol aracı 2. hafta raporuna bırakıldı.

## Gelecek Hafta Planı (1. hafta raporundaki — 2. haftada hesabı verilecek)
| # | Planlanan Çalışma | Hedef | Beklenen Çıktı |
|---|---|---|---|
| 1 | Ultralytics/OpenCV kurulumu + Google Colab (GPU) eğitim ortamı | H2 | Çalışan eğitim ortamı |
| 2 | Koli etiketi tam 892 görüntüyle YOLOv8 ilk eğitimi + 609 görüntü için koli önerileri | H2 | İlk mAP@0,5 + koli önerileri |
| 3 | Koli önerilerinin elle kontrolü/düzeltilmesi (yarı otomatik etiketleme) | H1 | Tam etiketli veri kümesi |
| 4 | Tüm veriyle YOLOv8 eğitimi ve test değerlendirmesi | H2 | Test mAP@0,5 (hedef ≥ 0,60) |

## Nerede kaldık? (04.12.2026)
- ✅ Veri hazır ve temizlendi: `veri/birlesik/` → 892 etiketi tam + 609 `koli_eksik/` görüntü (grup bazlı bölme)
- ✅ GitHub deposu açıldı
- ✅ Paketler kuruldu (04.12.2026). Ekran kartı yok → uzun eğitimler Google Colab'da yapılacak.
- ✅ Colab'da 1. eğitim yapıldı (04.12.2026): test koli AP 0,886; 603/609 görüntüye koli önerisi
- ⏭️ Sıradaki adımlar:
  1. ✅ `sonuc_egitim1.zip` indirildi → `veri/sonuc_egitim1/`
  2. `python src/oneri_kontrol.py` ile 609 görüntünün önerilerini elle onayla/düzelt (araç hazır)
  3. Onaylı kutuları etiketlere ekle → 2. eğitim (tüm veri, 50 tur) → H2: test mAP@0,5 ≥ 0,60
