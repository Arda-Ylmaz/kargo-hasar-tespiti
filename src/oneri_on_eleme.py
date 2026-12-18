"""
Koli önerilerinin kurala dayalı ön elemesi (elle kontrolden önce).

Neden: koli_eksik/ görüntülerinin 251'i aynı depo kamerasından (dosya adı "01GPE" içerir):
streç filmle sarılı bir palet + sağ üstte kesik görünen bir koli yığını. Bu karelerde
etiketleme kuralı şöyle konmuştur:
  1. Sarılı palet = tek koli (paleti saran kutu kalır).
  2. Sağ üstteki arka plan yığını etiketlenmez -> o bölgedeki öneriler silinir.
     (Kısmen görünüyor, hasar hesabına girmiyor; model onu bazı karelerde bulup bazılarında
      bulamadığı için tutarsız etiket üretirdi.)
  3. Tüm kareyi kaplayan öneri, yanında başka (daha dar) bir öneri varsa silinir
     (paleti değil, "sahneyi" kutulamış).
Diğer görüntülere dokunulmaz.

Girdi : veri/sonuc_egitim1/koli_onerileri/{bolum}/{ad}.txt   (modelin ham önerileri)
Çıktı : veri/koli_onerileri_elenmis/{bolum}/{ad}.txt         (aynı biçim, güven sütunu dahil)

Kullanım:   python src/oneri_on_eleme.py
"""

import os

from oneri_kontrol import BOLUMLER, ELENMIS_KLASORU, ONERI_KLASORU, gorev_listesi, onerileri_oku

# ----------------------------------------------------------------------------
# SABİTLER (koordinatlar 0-1 arası, YOLO biçimi: merkez x, merkez y, genişlik, yükseklik)
# ----------------------------------------------------------------------------
KAMERA_AD_PARCASI = "01GPE"     # depo kamerası karelerinin dosya adında geçen ortak parça

ARKA_PLAN_MIN_XC = 0.70         # merkez sağda ...
ARKA_PLAN_MAKS_YC = 0.30        # ... ve üstte ...
ARKA_PLAN_MAKS_W = 0.35         # ... ve küçük olan kutu = sağ üstteki arka plan yığını
ARKA_PLAN_MAKS_H = 0.45

TUM_KARE_MIN_W = 0.90           # genişliği ve yüksekliği bunları aşan kutu = "tüm kare"
TUM_KARE_MIN_H = 0.85


def arka_plan_mi(kutu):
    xc, yc, w, h = kutu[:4]
    return xc > ARKA_PLAN_MIN_XC and yc < ARKA_PLAN_MAKS_YC and w < ARKA_PLAN_MAKS_W and h < ARKA_PLAN_MAKS_H


def tum_kare_mi(kutu):
    return kutu[2] > TUM_KARE_MIN_W and kutu[3] > TUM_KARE_MIN_H


def ele(ad, oneriler):
    # Ne yapar: Kural 2 ve 3'ü uygular; silinen kutu sayısını da döner.
    if KAMERA_AD_PARCASI not in ad:
        return oneriler, 0
    kalan = [k for k in oneriler if not arka_plan_mi(k)]
    dar = [k for k in kalan if not tum_kare_mi(k)]
    if dar:                                  # en az bir dar kutu varsa tüm-kare kutuları gereksiz
        kalan = dar
    return kalan, len(oneriler) - len(kalan)


def yaz(yol, kutular):
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        for xc, yc, w, h, guven in kutular:
            f.write(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} {guven:.3f}\n")


def main():
    kamera, silinen = 0, 0
    for bolum, ad, _ in gorev_listesi():
        oneriler = onerileri_oku(os.path.join(ONERI_KLASORU, bolum, ad + ".txt"))
        kalan, n = ele(ad, oneriler)
        kamera += KAMERA_AD_PARCASI in ad
        silinen += n
        yaz(os.path.join(ELENMIS_KLASORU, bolum, ad + ".txt"), kalan)
    print(f"Kamera karesi: {kamera}   silinen öneri: {silinen}   -> {ELENMIS_KLASORU}")


if __name__ == "__main__":
    main()
