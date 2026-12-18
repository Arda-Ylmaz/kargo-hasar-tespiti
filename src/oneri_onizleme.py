"""
Koli önerilerini görsel olarak gösterir (Windows Gezgini'nde bakmak için).

Model önerisi olan kutular görüntünün üstüne çizilir:
  mavi kalın    : onaylanmış koli kutusu
  yeşil kalın   : koli önerisi, güven ≥ 0,7
  turuncu kalın : koli önerisi, güven < 0,7 (dikkat!)
  kırmızı ince  : görüntüdeki hasar etiketi (bağlam için; kontrol edilmez)

Çıktılar (veri/oneri_onizleme/):
  {bolum}/{ad}.jpg      : her görüntü tek tek, tam boy
  sayfalar/sayfa_NN.jpg : 12'li küçük resim sayfaları (numaralı, hızlı göz atmak için)
  liste.csv             : numara -> bölüm, ad, kutu sayısı, en düşük güven

Sıra oneri_kontrol.py ile aynıdır: şüpheliler (önerisi boş / güveni düşük) önce.

Kullanım:   python src/oneri_onizleme.py
"""

import csv
import os

import cv2
import numpy as np

from goruntu_kontrol import goruntu_oku
from oneri_kontrol import (GORUNTU_KLASORU, PROJE_KOKU, YUKSEK_GUVEN_ESIGI, RENK_YUKSEK, RENK_DUSUK,
                           RENK_ELLE, gorev_listesi, kutulari_yukle, normalden_piksele, onay_yolu)

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
CIKTI_KLASORU = os.path.join(PROJE_KOKU, "veri", "oneri_onizleme")
RENK_HASAR = (0, 0, 230)                # kırmızı (BGR)
HASAR_ADLARI = {1: "ezik", 2: "yirtik", 3: "islak"}

TEK_GORUNTU_UZUN_KENAR = 900            # tek tek kaydedilen görüntülerin uzun kenarı (piksel)
KARE_GENISLIK, KARE_YUKSEKLIK = 420, 340   # sayfadaki her küçük resmin boyutu
SAYFA_SUTUN, SAYFA_SATIR = 4, 3         # 4 x 3 = sayfa başına 12 görüntü


# ----------------------------------------------------------------------------
# ÇİZİM
# ----------------------------------------------------------------------------
def hasar_kutulari(bolum, ad):
    # Ne yapar: koli_eksik etiket dosyasındaki hasar kutularını (sınıf, xc, yc, w, h) okur.
    yol = os.path.join(GORUNTU_KLASORU, bolum, "labels", ad + ".txt")
    kutular = []
    if os.path.exists(yol):
        with open(yol, encoding="utf-8") as f:
            for satir in f:
                p = satir.split()
                if len(p) == 5:
                    kutular.append((int(p[0]), *map(float, p[1:])))
    return kutular


def ciz(goruntu, oneriler, hasarlar, uzun_kenar):
    # Ne yapar: Görüntüyü küçültür, üstüne hasar (ince) ve koli önerisi (kalın) kutularını çizer.
    olcek = uzun_kenar / max(goruntu.shape[:2])
    img = cv2.resize(goruntu, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    kalinlik = max(2, uzun_kenar // 200)
    for sinif, *kutu in hasarlar:
        x1, y1, x2, y2 = normalden_piksele(kutu, w, h)
        cv2.rectangle(img, (x1, y1), (x2, y2), RENK_HASAR, 1)
        cv2.putText(img, HASAR_ADLARI.get(sinif, "?"), (x1 + 2, max(y1 + 12, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, RENK_HASAR, 1, cv2.LINE_AA)
    for kutu in oneriler:
        if kutu[4] is None:                     # onaylı / elle çizilmiş kutu: mavi, güven yazılmaz
            x1, y1, x2, y2 = normalden_piksele(kutu, w, h)
            cv2.rectangle(img, (x1, y1), (x2, y2), RENK_ELLE, kalinlik)
            continue
        renk = RENK_YUKSEK if kutu[4] >= YUKSEK_GUVEN_ESIGI else RENK_DUSUK
        x1, y1, x2, y2 = normalden_piksele(kutu, w, h)
        cv2.rectangle(img, (x1, y1), (x2, y2), renk, kalinlik)
        cv2.putText(img, f"{kutu[4]:.2f}", (x1 + 4, min(y2 - 6, h - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2, cv2.LINE_AA)
    return img


def kareye_yerlestir(img, numara, bilgi):
    # Ne yapar: Küçük resmi sabit boyutlu beyaz kareye ortalar, sol üste numara yazar.
    kare = np.full((KARE_YUKSEKLIK, KARE_GENISLIK, 3), 255, dtype=np.uint8)
    olcek = min((KARE_GENISLIK - 4) / img.shape[1], (KARE_YUKSEKLIK - 24) / img.shape[0])
    kucuk = cv2.resize(img, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    y0 = 22 + (KARE_YUKSEKLIK - 22 - kucuk.shape[0]) // 2
    x0 = (KARE_GENISLIK - kucuk.shape[1]) // 2
    kare[y0:y0 + kucuk.shape[0], x0:x0 + kucuk.shape[1]] = kucuk
    cv2.putText(kare, f"#{numara}  {bilgi}", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return kare


def goruntu_yaz(yol, img):
    # cv2.imwrite Türkçe yolda çalışmadığı için: belleğe kodla, NumPy ile yaz
    basarili, baytlar = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if basarili:
        baytlar.tofile(yol)


# ----------------------------------------------------------------------------
# ANA AKIŞ
# ----------------------------------------------------------------------------
def main():
    gorevler = gorev_listesi()
    os.makedirs(os.path.join(CIKTI_KLASORU, "sayfalar"), exist_ok=True)
    kareler, satirlar = [], []
    sayfa_basina = SAYFA_SUTUN * SAYFA_SATIR

    for numara, (bolum, ad, yol) in enumerate(gorevler, start=1):
        goruntu = goruntu_oku(yol)
        if goruntu is None:
            continue
        oneriler = kutulari_yukle(bolum, ad)      # onaylıysa onaylı kutular, değilse (elenmiş) öneriler
        hasarlar = hasar_kutulari(bolum, ad)
        en_dusuk = min((k[4] for k in oneriler if k[4] is not None), default=0.0)
        durum = "ONAYLI" if os.path.exists(onay_yolu(bolum, ad)) else "kontrol bekliyor"

        os.makedirs(os.path.join(CIKTI_KLASORU, bolum), exist_ok=True)
        goruntu_yaz(os.path.join(CIKTI_KLASORU, bolum, f"{numara:03d}_{ad}.jpg"),
                    ciz(goruntu, oneriler, hasarlar, TEK_GORUNTU_UZUN_KENAR))
        kareler.append(kareye_yerlestir(ciz(goruntu, oneriler, hasarlar, KARE_GENISLIK), numara,
                                        f"{len(oneriler)} kutu  {durum}"))
        satirlar.append({"no": numara, "bolum": bolum, "ad": ad,
                         "kutu": len(oneriler), "en_dusuk_guven": f"{en_dusuk:.3f}", "durum": durum})

    # 12'li sayfalar
    for s in range(0, len(kareler), sayfa_basina):
        grup = kareler[s:s + sayfa_basina]
        grup += [np.full_like(kareler[0], 255)] * (sayfa_basina - len(grup))   # son sayfayı doldur
        sayfa = np.vstack([np.hstack(grup[r * SAYFA_SUTUN:(r + 1) * SAYFA_SUTUN]) for r in range(SAYFA_SATIR)])
        goruntu_yaz(os.path.join(CIKTI_KLASORU, "sayfalar", f"sayfa_{s // sayfa_basina + 1:02d}.jpg"), sayfa)

    with open(os.path.join(CIKTI_KLASORU, "liste.csv"), "w", newline="", encoding="utf-8-sig") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), delimiter=";")
        yazici.writeheader()
        yazici.writerows(satirlar)
    print(f"{len(satirlar)} görüntü, {-(-len(kareler) // sayfa_basina)} sayfa -> {CIKTI_KLASORU}")


if __name__ == "__main__":
    main()
