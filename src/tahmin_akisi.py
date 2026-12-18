"""
Uçtan uca tahmin akışı: fotoğraf -> YOLO (koli + hasar kutuları) -> H3 şiddet hesabı -> derece.

H3 (hasar_siddet.py) şimdiye kadar ETİKET kutularıyla çalıştı (%77). Gerçek kullanımda kutular
modelden gelir; bu dosya ikisini birleştirir. Şiddet hesabının kendisi yeniden yazılmadı,
hasar_siddet.py'deki fonksiyonlar import edilerek kullanılır.

Kullanım:
  python src/tahmin_akisi.py --resim test_gorselleri/ornek.jpg     # tek fotoğraf: en güvenli koli
  python src/tahmin_akisi.py --degerlendir                          # test kümesindeki hasarlı kolilerde uyum

Teori: kavram_rehberi.md bölüm 9 (tahmin kutusu, güven eşiği, NMS, IoU eşleştirme)
"""

import argparse
import csv
import os
from collections import Counter

import cv2

from goruntu_kontrol import goruntu_oku
from hasar_siddet import (KOLI_SINIF_NO, SINIF_ADLARI, alan, cokgen_maskesi, degerlendirilecekler, derece,
                          gercek_oran, goruntu_yaz, hasarlari_kolilere_ata, kesisim, koli_hasar_orani,
                          kutulari_oku, parlaklik_kanali)

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_YOLU = os.path.join(PROJE_KOKU, "veri", "sonuc_egitim2", "egitimler", "egitim2b_v8s_tam", "weights", "best.pt")
CIKTI_KLASORU = os.path.join(PROJE_KOKU, "sonuclar", "uctan_uca")

CONF_ESIGI = 0.25               # güveni bunun altındaki kutular atılır (Ultralytics varsayılanı)
NMS_IOU_ESIGI = 0.7             # NMS: aynı sınıftan kutular bu IoU'yu aşarsa zayıf olan silinir
GORUNTU_BOYUTU = 640            # eğitimdeki boyutla aynı (farklı boyut başarıyı düşürür)
ESLESME_IOU_ESIGI = 0.5         # tahmin koli ile etiket koli "aynı koli" sayılsın diye (mAP@0,5 ile aynı ölçüt)
ORNEK_SAYISI = 6

# Çizim renkleri (BGR)
RENK_KOLI = (255, 160, 0)
RENK_HASAR = {"ezik": (0, 165, 255), "yirtik": (0, 0, 255), "islak": (255, 0, 160)}


# ----------------------------------------------------------------------------
# YOLO
# ----------------------------------------------------------------------------
def model_yukle(yol=MODEL_YOLU):
    # Ne yapar: Eğitilmiş YOLO ağırlıklarını yükler.
    # Neden burada import: Ultralytics ağır bir kütüphane; yalnızca tahmin gerektiğinde yüklensin.
    from ultralytics import YOLO
    if not os.path.exists(yol):
        raise FileNotFoundError(f"Model bulunamadı: {yol} (sonuc_egitim2.zip veri/ içine açılmalı)")
    return YOLO(yol)


def yolo_tahmin(model, goruntu):
    # Ne yapar: Görüntüde koli ve hasar kutularını bulur; (sınıf, güven, x1, y1, x2, y2) listesi döner.
    # Neden conf + iou: Düşük güvenli kutular atılır, NMS aynı nesnenin tekrar eden kutularını siler.
    sonuc = model.predict(goruntu, conf=CONF_ESIGI, iou=NMS_IOU_ESIGI, imgsz=GORUNTU_BOYUTU, verbose=False)[0]
    h, w = goruntu.shape[:2]
    kutular = []
    for sinif, guven, xyxy in zip(sonuc.boxes.cls.tolist(), sonuc.boxes.conf.tolist(), sonuc.boxes.xyxy.tolist()):
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
        kutular.append((int(sinif), float(guven), max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)))
    return kutular


def iou(a, b):
    # Ne yapar: İki kutunun kesişim / birleşim oranı (0 = hiç değmiyor, 1 = tam üst üste).
    k = kesisim(a, b)
    if k is None:
        return 0.0
    return alan(k) / (alan(a) + alan(b) - alan(k))


# ----------------------------------------------------------------------------
# KOLİ BAŞINA ŞİDDET
# ----------------------------------------------------------------------------
def kolileri_degerlendir(goruntu, tahminler, yalnizca_en_guvenli=False):
    # Ne yapar: Tahmin kutularından her koli için hasarları, oranı ve dereceyi hesaplar.
    # Neden hasar_siddet fonksiyonları: Etiketle doğrulanan yöntemin AYNISI çalışsın; fark yalnızca kutulardan gelsin.
    koliler = sorted([t for t in tahminler if t[0] == KOLI_SINIF_NO], key=lambda t: -t[1])
    if yalnizca_en_guvenli:
        koliler = koliler[:1]
    hasarlar = [t for t in tahminler if t[0] != KOLI_SINIF_NO]
    guven = {tuple(t[2:]): t[1] for t in tahminler}

    # hasar_siddet.hasarlari_kolilere_ata (sınıf, x1, y1, x2, y2) bekler -> güveni ayırıp veriyoruz
    sade = [(t[0], *t[2:]) for t in koliler + hasarlar]
    koli_kutulari, atama = hasarlari_kolilere_ata(sade)
    v = parlaklik_kanali(goruntu)
    sonuclar = []
    for i, koli in enumerate(koli_kutulari):
        kayit = {"koli": tuple(koli), "koli_guven": guven[tuple(koli)], "hasarlar": [], "oran": 0.0, "derece": "hasarsiz"}
        for sinif, *kutu in atama[i]:
            # atama koli dışına taşan kısmı kestiği için güveni en çok örtüşen orijinal kutudan alırız
            kaynak = max(hasarlar, key=lambda t: iou(tuple(kutu), tuple(t[2:])) if t[0] == sinif else -1)
            kayit["hasarlar"].append({"tur": SINIF_ADLARI[sinif], "guven": kaynak[1], "kutu": tuple(kutu)})
        if atama[i] and alan(koli) > 0:
            oran, maske, _, _ = koli_hasar_orani(v, koli, atama[i])
            kayit.update(oran=oran, derece=derece(oran), maske=maske)
        sonuclar.append(kayit)
    return sonuclar


def mesaj(sonuclar):
    # Ne yapar: Kullanıcıya anlaşılır özet cümlesi üretir (koli yok / hasar yok / derece).
    if not sonuclar:
        return "Fotoğrafta koli bulunamadı (güven eşiği %.2f). Koliyi kadraja tam alıp yeniden çekin." % CONF_ESIGI
    s = sonuclar[0]
    if not s["hasarlar"]:
        return f"Koli bulundu (güven {s['koli_guven']:.2f}) ama hasar tespit edilmedi."
    turler = ", ".join(sorted({h["tur"] for h in s["hasarlar"]}))
    return f"Koli (güven {s['koli_guven']:.2f}): {turler} — hasar oranı %{s['oran']:.1f} -> {s['derece'].upper()}"


# ----------------------------------------------------------------------------
# GÖRSEL
# ----------------------------------------------------------------------------
def yazi_kutusu(goruntu, yazi, x, y, renk):
    # Ne yapar: Okunaklı olsun diye yazının arkasına dolu renkli şerit koyar.
    olcek = max(goruntu.shape[1] / 1000, 0.5)
    (w, h), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, olcek, 2)
    y = max(y, h + 6)
    cv2.rectangle(goruntu, (x, y - h - 6), (x + w + 4, y), renk, -1)
    cv2.putText(goruntu, yazi, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, olcek, (255, 255, 255), 2, cv2.LINE_AA)


def ciz(goruntu, sonuclar):
    # Ne yapar: Hasar maskesini kırmızımsı boyar; koli ve hasar kutularını, tür/güven ve dereceyi yazar.
    cizim = goruntu.copy()
    kalinlik = max(goruntu.shape[1] // 400, 2)
    for s in sonuclar:
        x1, y1, x2, y2 = s["koli"]
        if "maske" in s:
            bolge = cizim[y1:y2, x1:x2]
            bolge[s["maske"] > 0] = (0.5 * bolge[s["maske"] > 0] + [0, 0, 127]).astype("uint8")
        for h in s["hasarlar"]:
            hx1, hy1, hx2, hy2 = h["kutu"]
            cv2.rectangle(cizim, (hx1, hy1), (hx2, hy2), RENK_HASAR[h["tur"]], kalinlik)
            yazi_kutusu(cizim, f"{h['tur']} {h['guven']:.2f}", hx1, hy1, RENK_HASAR[h["tur"]])
        cv2.rectangle(cizim, (x1, y1), (x2, y2), RENK_KOLI, kalinlik)
        ozet = f"koli {s['koli_guven']:.2f} | %{s['oran']:.1f} {s['derece'].upper()}"
        yazi_kutusu(cizim, ozet, x1, y2 if y2 < goruntu.shape[0] - 10 else y2 - 10, RENK_KOLI)
    return cizim


# ----------------------------------------------------------------------------
# TEK FOTOĞRAF
# ----------------------------------------------------------------------------
def tahmin_et(resim_yolu, model=None):
    # Ne yapar: Tek fotoğrafta uçtan uca akış. Dönüş: (sonuç listesi, mesaj, çizilmiş görüntü).
    # Sonuç listesi JSON'a uygun: tür, güven, kutu, oran, derece (maske dışarıda bırakılır).
    goruntu = goruntu_oku(resim_yolu)
    if goruntu is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {resim_yolu}")
    model = model or model_yukle()
    sonuclar = kolileri_degerlendir(goruntu, yolo_tahmin(model, goruntu), yalnizca_en_guvenli=True)
    disari = [{k: v for k, v in s.items() if k != "maske"} for s in sonuclar]
    return disari, mesaj(sonuclar), ciz(goruntu, sonuclar)


# ----------------------------------------------------------------------------
# DEĞERLENDİRME: test kümesindeki hasarlı koliler
# ----------------------------------------------------------------------------
def hata_nedeni(etiket_turler, tahmin, sistem_derece, gercek_derece):
    # Ne yapar: Yanlış derecenin nedenini sınıflandırır (raporda sayılabilsin diye).
    if tahmin is None:
        return "koli kaçırıldı"
    if not tahmin["hasarlar"]:
        return "hasar kaçırıldı"
    if sistem_derece == gercek_derece:
        return ""
    tahmin_turler = {h["tur"] for h in tahmin["hasarlar"]}
    if not (tahmin_turler & etiket_turler):
        return "yanlış tür"
    return "oran sapması"


def degerlendir(bolum="test"):
    # Ne yapar: H3'teki aynı 87 hasarlı koli üzerinde akışı çalıştırır. Gerçek derece yine çokgen + ETİKET
    #   koli kutusundan hesaplanır (H3 ile aynı ölçüt); sistemin derecesi ise tamamen tahmin kutularından gelir.
    model = model_yukle()
    satirlar = []
    ornek_adaylari = []
    for ad, resim, etiket, cokgen in degerlendirilecekler(bolum):
        goruntu = goruntu_oku(resim)
        h, w = goruntu.shape[:2]
        etiket_kutular = kutulari_oku(etiket, w, h)
        maske = cokgen_maskesi(cokgen, w, h)
        etiket_koliler, etiket_atama = hasarlari_kolilere_ata(etiket_kutular)
        tahminler = kolileri_degerlendir(goruntu, yolo_tahmin(model, goruntu))
        for i, koli in enumerate(etiket_koliler):
            if not etiket_atama[i] or alan(koli) == 0:
                continue                                    # H3'teki gibi yalnızca hasarlı koliler
            gercek = gercek_oran(maske, koli)
            # IoU ile eşleştirme: bu etiket kolisine en çok örtüşen tahmin koli (IoU >= 0,5)
            en_iyi = max(tahminler, key=lambda t: iou(koli, t["koli"]), default=None)
            if en_iyi is not None and iou(koli, en_iyi["koli"]) < ESLESME_IOU_ESIGI:
                en_iyi = None
            sistem = en_iyi["derece"] if en_iyi else "bulunamadi"
            etiket_turler = {SINIF_ADLARI[a[0]] for a in etiket_atama[i]}
            satirlar.append({
                "ad": ad, "etiket_turler": "+".join(sorted(etiket_turler)),
                "tahmin_turler": "+".join(sorted({x["tur"] for x in en_iyi["hasarlar"]})) if en_iyi else "",
                "koli_iou": f"{iou(koli, en_iyi['koli']):.2f}" if en_iyi else "",
                "oran": f"{en_iyi['oran']:.2f}" if en_iyi else "", "gercek": f"{gercek:.2f}",
                "sistem_derece": sistem, "gercek_derece": derece(gercek),
                "hata_nedeni": hata_nedeni(etiket_turler, en_iyi, sistem, derece(gercek)),
            })
            ornek_adaylari.append((satirlar[-1], resim, goruntu, tahminler))
    return satirlar, ornek_adaylari


def ornekleri_kaydet(ornek_adaylari):
    # Ne yapar: 3 doğru (her dereceden bir) + 3 yanlış (her hata nedeninden bir) örneğin çizimini kaydeder.
    # Neden: Sunumda hem başarı hem de hata türleri görünsün.
    klasor = os.path.join(CIKTI_KLASORU, "ornekler")
    os.makedirs(klasor, exist_ok=True)
    secilen, gorulen = [], set()
    for aday in ornek_adaylari:
        satir = aday[0]
        anahtar = ("dogru", satir["gercek_derece"]) if not satir["hata_nedeni"] else ("yanlis", satir["hata_nedeni"])
        if anahtar not in gorulen and sum(s[0] == anahtar[0] for s in gorulen) < ORNEK_SAYISI // 2:
            gorulen.add(anahtar)
            secilen.append(aday)
    ascii_tablo = str.maketrans("çğıöşüÇĞİÖŞÜ ", "cgiosuCGIOSU_")    # dosya adında Türkçe karakter olmasın
    for satir, _, goruntu, tahminler in secilen:
        durum = "dogru" if not satir["hata_nedeni"] else "yanlis_" + satir["hata_nedeni"].translate(ascii_tablo)
        ad = f"{durum}_{satir['gercek_derece']}_{satir['ad'][:35]}.jpg"
        goruntu_yaz(os.path.join(klasor, ad), ciz(goruntu, tahminler))
    return len(secilen)


def main():
    ayrac = argparse.ArgumentParser(description="Uçtan uca: YOLO + hasar şiddeti")
    ayrac.add_argument("--resim", help="tek fotoğraf yolu")
    ayrac.add_argument("--degerlendir", action="store_true", help="test kümesindeki hasarlı kolilerde uyum ölç")
    arg = ayrac.parse_args()
    os.makedirs(CIKTI_KLASORU, exist_ok=True)

    if arg.resim:
        sonuclar, yazi, cizim = tahmin_et(arg.resim)
        print(yazi)
        for s in sonuclar:
            for h in s["hasarlar"]:
                print(f"  - {h['tur']:6} güven {h['guven']:.2f}  kutu {h['kutu']}")
        cikti = os.path.join(CIKTI_KLASORU, "tahmin_" + os.path.splitext(os.path.basename(arg.resim))[0] + ".jpg")
        goruntu_yaz(cikti, cizim)
        print(f"Görsel: {cikti}")

    if arg.degerlendir:
        satirlar, adaylar = degerlendir()
        ayni = sum(s["sistem_derece"] == s["gercek_derece"] for s in satirlar)
        print(f"\nUçtan uca derece uyumu: {ayni}/{len(satirlar)} = %{100 * ayni / len(satirlar):.1f}  (etiket kutularıyla: %77)")
        print("Hata nedenleri:", dict(Counter(s["hata_nedeni"] for s in satirlar if s["hata_nedeni"])))
        csv_yolu = os.path.join(CIKTI_KLASORU, "test_uctan_uca.csv")
        with open(csv_yolu, "w", newline="", encoding="utf-8-sig") as f:
            yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), delimiter=";")
            yazici.writeheader()
            yazici.writerows(satirlar)
        print(f"CSV: {csv_yolu}\n{ornekleri_kaydet(adaylar)} örnek görsel: {os.path.join(CIKTI_KLASORU, 'ornekler')}")


if __name__ == "__main__":
    main()
