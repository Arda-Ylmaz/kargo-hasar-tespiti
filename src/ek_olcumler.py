"""
Final raporu için ek ölçümler. Hiçbir ayarı değiştirmez; hasar_siddet.py ve tahmin_akisi.py'deki
seçilmiş ayarları (T = 30, Gauss 5x5, açma 5x5, kapama 9x9, model 3a) olduğu gibi ölçer.

Bölümler (birbirinden bağımsız, ayrı ayrı çalıştırılabilir):
  python src/ek_olcumler.py maske-iou      # a) sistem maskesi ile çokgen maskesinin IoU'su (test, 70 koli)
  python src/ek_olcumler.py temel          # b) temel yöntemler: hep hafif, tüm kutu, Otsu, T = 30 (test)
  python src/ek_olcumler.py ablasyon       # c) Gauss'suz / morfolojisiz / tam + T duyarlılığı (yalnız train+valid)
  python src/ek_olcumler.py ezik-kaynak --bolum valid   # d) kaynağa göre bulunan ezik (train / valid / test)
  python src/ek_olcumler.py ezik-derece    # e) ezikli test kolilerinde derece uyumu (%80'e KATILMAZ)

Teori: kavram_rehberi.md bölüm 7.4 (IoU), 8b (eşik seçimi), 9h (ablasyon, temel yöntem, makro F1)
"""

import argparse
import csv
import os
from collections import Counter
from multiprocessing import Pool

import cv2
import numpy as np

import hasar_siddet as hs
from goruntu_kontrol import goruntu_oku

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
CIKTI = hs.CIKTI_KLASORU
H2_CIKTI = os.path.join(hs.PROJE_KOKU, "sonuclar", "h2")
VERI = os.path.join(hs.PROJE_KOKU, "veri")
H3_VERISI = os.path.join(VERI, "birlesik_h3_temiz")    # H3'ün değerlendirildiği küme (koli etiketi baştan tam)
TAM_VERI = os.path.join(VERI, "birlesik_temiz")        # onaylı koli kutuları eklenmiş tüm görüntüler
COKGENLER = os.path.join(VERI, "birlesik", "cokgen")   # tüm görüntülerin özgün çokgenleri

T_ADAYLARI = hs.KALIBRASYON_ADAYLARI                   # 5, 10, ..., 50
EZIK_KUMESI = "kargo-ezik-set"                         # Dataset_puncture_1; YALNIZCA bir kısmı depo kamerası
# Ne yapar: Tek depo kamerasının ("Camera 01") karelerini adından tanır.
# Neden ad öneki: Görüntülere bakıldı; ezik kümesinin kalanı streçli palet ve stok koli fotoğrafı, depo kamerası değil.
DEPO_KAMERASI_ONEKI = "kargo-ezik-set__01GPE"
SUREC_SAYISI = 4                                       # ablasyonda aynı anda çalışan süreç
EZIK_NO = hs.SINIF_ADLARI.index("ezik")
TESPIT_CONF = 0.25                                     # tahmin_akisi.py'deki güven eşiği
TESPIT_IOU = 0.5                                       # "bulundu" sayılması için gereken örtüşme


# ----------------------------------------------------------------------------
# KOLİLERİ OKUMA VE MASKE ÜRETME
# ----------------------------------------------------------------------------
def kolileri_yukle(veri, bolum, parca=0, parca_sayisi=1):
    # Ne yapar: Çokgeni olan her görüntüdeki hasarlı kolileri; V kanalı (Gauss'lu ve ham), kutular ve
    #   gerçek (çokgen) maskeyle birlikte sırayla verir.
    # Neden generator (yield): Yüzlerce görüntü belleğe birden alınmasın.
    etiketler = os.path.join(veri, bolum, "labels")
    resimler = os.path.join(veri, bolum, "images")
    for dosya in sorted(os.listdir(resimler))[parca::parca_sayisi]:   # paralel çalışmada her süreç kendi payını okur
        ad = os.path.splitext(dosya)[0]
        cokgen_yolu = os.path.join(COKGENLER, bolum, ad + ".txt")
        if not os.path.exists(cokgen_yolu):
            continue
        goruntu = goruntu_oku(os.path.join(resimler, dosya))
        yukseklik, genislik = goruntu.shape[:2]
        kutular = hs.kutulari_oku(os.path.join(etiketler, ad + ".txt"), genislik, yukseklik)
        koliler, atama = hs.hasarlari_kolilere_ata(kutular)
        cokgen = hs.cokgen_maskesi(cokgen_yolu, genislik, yukseklik)
        v_gauss = hs.parlaklik_kanali(goruntu)
        v_ham = cv2.cvtColor(goruntu, cv2.COLOR_BGR2HSV)[:, :, 2]
        for i, koli in enumerate(koliler):
            if atama[i] and hs.alan(koli) > 0:
                x1, y1, x2, y2 = koli
                yield {"ad": ad, "koli": koli, "hasarlar": atama[i], "v_gauss": v_gauss, "v_ham": v_ham,
                       "gercek_maske": cokgen[y1:y2, x1:x2],
                       "turler": "+".join(sorted({hs.SINIF_ADLARI[h[0]] for h in atama[i]}))}


def sistem_maskesi(k, yontem="global", esik=hs.GLOBAL_ESIK, gauss=True, morfoloji=True):
    # Ne yapar: Bir kolinin hasar maskesini üretir; adımlar tek tek kapatılabilir.
    # Neden ayrı fonksiyon: Ablasyonda bir adımı çıkarıp gerisini AYNI bırakmak gerekir.
    v = k["v_gauss"] if gauss else k["v_ham"]
    x1, y1, x2, y2 = k["koli"]
    maske = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    v_ref = hs.saglam_referans(v, k["koli"], k["hasarlar"])
    for _, hx1, hy1, hx2, hy2 in k["hasarlar"]:
        bolge = maske[hy1 - y1:hy2 - y1, hx1 - x1:hx2 - x1]
        if yontem == "tum_kutu":
            bolge[:] = 1                                 # eşikleme yok: kutunun tamamı hasar
            continue
        parca, _, _ = hs.hasar_maskesi(v[hy1:hy2, hx1:hx2], v_ref, yontem, esik)
        if morfoloji:
            parca = hs.morfoloji(parca)
        np.maximum(bolge, parca, out=bolge)              # çakışan kutular bir kez sayılsın
    return maske


def oran(maske):
    return 100.0 * maske.sum() / maske.size


def maske_iou(a, b):
    # Ne yapar: İki ikili maskenin kesişim / birleşim oranı. İkisi de boşsa tanımsız (NaN).
    birlesim = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / birlesim if birlesim else float("nan")


def olc(k, maske):
    # Ne yapar: Bir maskeyi gerçek maskeyle karşılaştırıp tek satırlık sonuç verir.
    s, g = oran(maske), oran(k["gercek_maske"])
    return {"ad": k["ad"], "turler": k["turler"], "oran": s, "gercek": g, "sistem_derece": hs.derece(s),
            "gercek_derece": hs.derece(g), "maske_iou": maske_iou(maske, k["gercek_maske"])}


# ----------------------------------------------------------------------------
# ÖLÇÜTLER VE CSV
# ----------------------------------------------------------------------------
def makro_f1(satirlar):
    # Ne yapar: Her derece için F1 = 2TP / (2TP + FP + FN) bulur, üç derecenin ortalamasını alır.
    # Neden makro: Hafif koliler çoğunlukta; ortalama, az görülen "ağır"a da eşit ağırlık verir.
    f1ler = []
    for d in hs.DERECELER:
        tp = sum(s["sistem_derece"] == d and s["gercek_derece"] == d for s in satirlar)
        fp = sum(s["sistem_derece"] == d and s["gercek_derece"] != d for s in satirlar)
        fn = sum(s["sistem_derece"] != d and s["gercek_derece"] == d for s in satirlar)
        f1ler.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1ler) / len(f1ler)


def ozet(satirlar):
    dogru = sum(s["sistem_derece"] == s["gercek_derece"] for s in satirlar)
    farklar = [abs(s["oran"] - s["gercek"]) for s in satirlar if s["oran"] is not None]
    ioular = [s["maske_iou"] for s in satirlar if s["maske_iou"] is not None]
    return {"koli": len(satirlar), "dogru": dogru, "derece_uyumu_%": round(100 * dogru / len(satirlar), 1),
            "makro_F1": round(makro_f1(satirlar), 3),
            "ort_mutlak_oran_farki": round(float(np.mean(farklar)), 1) if farklar else "",
            "ort_maske_IoU": round(float(np.nanmean(ioular)), 3) if ioular else ""}


def csv_yaz(ad, satirlar, klasor=CIKTI):
    yol = os.path.join(klasor, ad)
    with open(yol, "w", newline="", encoding="utf-8-sig") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), delimiter=";")
        yazici.writeheader()
        for s in satirlar:
            yazici.writerow({k: f"{v:.4f}" if isinstance(v, float) and k in ("oran", "gercek", "maske_iou") else v
                             for k, v in s.items()})
    print("CSV:", yol)


# ----------------------------------------------------------------------------
# BÖLÜMLER
# ----------------------------------------------------------------------------
def maske_iou_olc():
    satirlar = [olc(k, sistem_maskesi(k)) for k in kolileri_yukle(H3_VERISI, "test")]
    csv_yaz("test_maske_iou.csv", satirlar)
    for grup in ("hepsi", "yirtik", "islak", "islak+yirtik"):
        degerler = [s["maske_iou"] for s in satirlar if grup in ("hepsi", s["turler"])]
        print(f"{grup:13} n={len(degerler):2}  ortalama {np.nanmean(degerler):.3f}  medyan {np.nanmedian(degerler):.3f}"
              f"  tanımsız {int(np.isnan(degerler).sum())}")
    print("H3 kontrol:", ozet(satirlar))


def temel_yontemler():
    yontemler = {"hep hafif": None, "tum kutu": "tum_kutu", "otsu": "otsu", "global T=30": "global"}
    satirlar = {ad: [] for ad in yontemler}
    for k in kolileri_yukle(H3_VERISI, "test"):
        for ad, yontem in yontemler.items():
            if yontem is None:                           # ölçüm yapmaz: oran ve maske tanımsız
                satirlar[ad].append({**olc(k, sistem_maskesi(k)), "oran": None, "maske_iou": None,
                                     "sistem_derece": "hafif"})
            else:
                satirlar[ad].append(olc(k, sistem_maskesi(k, yontem)))
    tablo = [{"yontem": ad, **ozet(s)} for ad, s in satirlar.items()]
    csv_yaz("test_temel_yontemler.csv", tablo)
    csv_yaz("test_otsu_oranlar.csv", [{a: s[a] for a in ("ad", "turler", "oran", "gercek", "sistem_derece",
                                                       "gercek_derece")} for s in satirlar["otsu"]])
    for t in tablo:
        print(t)


VARYANTLAR = {"tam yontem": {}, "Gauss'suz": {"gauss": False}, "morfolojisiz": {"morfoloji": False}}
ESIK_EGRISI = {f"T={t}": {"esik": t} for t in T_ADAYLARI}


def ablasyon_parcasi(is_tanimi):
    # Ne yapar: Bir bölümün görüntülerinin bir payında bütün varyantları ölçer (tek süreçlik iş).
    bolum, parca = is_tanimi
    satirlar = {ad: [] for ad in {**VARYANTLAR, **ESIK_EGRISI}}
    for k in kolileri_yukle(H3_VERISI, bolum, parca, SUREC_SAYISI):
        for ad, secenek in {**VARYANTLAR, **ESIK_EGRISI}.items():
            satirlar[ad].append(olc(k, sistem_maskesi(k, **secenek)))
    return satirlar


def ablasyon():
    # Neden yalnız train+valid: Adım ve eşik kararları test kümesine bakılmadan verilmeli.
    satirlar = {ad: [] for ad in {**VARYANTLAR, **ESIK_EGRISI}}
    isler = [(bolum, p) for bolum in ("train", "valid") for p in range(SUREC_SAYISI)]
    with Pool(SUREC_SAYISI) as havuz:
        for parca in havuz.imap(ablasyon_parcasi, isler):
            for ad in satirlar:
                satirlar[ad] += parca[ad]
    csv_yaz("ablasyon_train_valid.csv", [{"varyant": ad, **ozet(satirlar[ad])} for ad in VARYANTLAR])
    csv_yaz("esik_duyarliligi_train_valid.csv", [{"T": t, **ozet(satirlar[f"T={t}"])} for t in T_ADAYLARI])
    for ad, s in satirlar.items():
        print(f"{ad:14}", ozet(s))


def eslestir(tahminler, etiketler, ayni_sinif):
    # Ne yapar: Tahminleri güven sırasıyla, IoU'su en yüksek ve henüz eşleşmemiş etikete bağlar (IoU ≥ 0,5).
    # Neden bire bir: Aynı eziği gösteren iki kutu iki kez "bulundu" sayılmasın.
    from tahmin_akisi import iou
    bos, ciftler = set(range(len(etiketler))), []
    for t in sorted(tahminler, key=lambda t: -t[1]):
        adaylar = [(iou(t[2:], etiketler[j][1:]), j) for j in bos if not ayni_sinif or etiketler[j][0] == t[0]]
        en_iyi = max(adaylar, default=(0, None))
        if en_iyi[0] >= TESPIT_IOU:
            bos.remove(en_iyi[1])
            ciftler.append((t, etiketler[en_iyi[1]]))
        else:
            ciftler.append((t, None))
    return ciftler, [etiketler[j] for j in bos]


def ezik_grubu(dosya):
    # Ne yapar: Görüntünün hangi sahne türünden geldiğini adından söyler.
    if dosya.startswith(DEPO_KAMERASI_ONEKI):
        return "depo kamerasi"
    return "ezik kumesinin kalani" if dosya.startswith(EZIK_KUMESI) else "kargo-hasar"


def ezik_kaynak(bolum):
    # Ne yapar: Ezikleri kaynağa göre ayrı sayar; valid ve testte tüm sınıfların karışıklık matrisini de yazar.
    # Neden: "Eğitimdeki ezikler tek kameradan" açıklaması doğruysa depo ezikleri daha iyi bulunmalı.
    from tahmin_akisi import model_yukle, yolo_tahmin
    model, sayac, n = model_yukle(), Counter(), len(hs.SINIF_ADLARI)
    matris = np.zeros((n + 1, n + 1), dtype=int)         # satır = gerçek, sütun = tahmin, son = arka plan
    resimler = os.path.join(TAM_VERI, bolum, "images")
    for dosya in sorted(os.listdir(resimler)):
        etiket_yolu = os.path.join(TAM_VERI, bolum, "labels", os.path.splitext(dosya)[0] + ".txt")
        with open(etiket_yolu, encoding="utf-8") as f:
            ezik_var = any(satir.split()[:1] == [str(EZIK_NO)] for satir in f)
        if bolum == "train" and not ezik_var:
            continue                                     # train'de yalnız ezik sayılır, matris gerekmez
        goruntu = goruntu_oku(os.path.join(resimler, dosya))
        h, w = goruntu.shape[:2]
        etiketler = hs.kutulari_oku(etiket_yolu, w, h)
        tahminler = [t for t in yolo_tahmin(model, goruntu) if t[1] >= TESPIT_CONF]
        grup = ezik_grubu(dosya)
        # 1) Ezik sayımı: yalnız ezik kutuları kendi arasında eşlenir
        ciftler, _ = eslestir([t for t in tahminler if t[0] == EZIK_NO],
                              [e for e in etiketler if e[0] == EZIK_NO], ayni_sinif=True)
        sayac[grup, "toplam"] += sum(e[0] == EZIK_NO for e in etiketler)
        sayac[grup, "bulunan"] += sum(e is not None for _, e in ciftler)
        sayac[grup, "sahte"] += sum(e is None for _, e in ciftler)
        # 2) Karışıklık matrisi: tüm sınıflar birlikte eşlenir (yanlış türe giden de görünür)
        ciftler, kacan = eslestir(tahminler, etiketler, ayni_sinif=False)
        for t, e in ciftler:
            matris[e[0] if e else n, t[0]] += 1
        for e in kacan:
            matris[e[0], n] += 1
    os.makedirs(H2_CIKTI, exist_ok=True)
    tablo = []
    for grup in ("depo kamerasi", "ezik kumesinin kalani", "kargo-hasar"):
        b, t = sayac[grup, "bulunan"], sayac[grup, "toplam"]
        tablo.append({"bolum": bolum, "kaynak": grup, "bulunan_ezik": b, "toplam_ezik": t,
                      "bulma_orani_%": round(100 * b / t, 1),
                      "sahte_ezik_kutusu": "" if bolum == "train" else sayac[grup, "sahte"]})
        print(tablo[-1])
    csv_yaz(f"ezik_kaynak_3a_{bolum}.csv", tablo, H2_CIKTI)
    if bolum != "train":
        basliklar = hs.SINIF_ADLARI + ["arka_plan"]
        csv_yaz(f"karisiklik_3a_{bolum}.csv", [{"gercek\\tahmin": a, **dict(zip(basliklar, map(int, s)))}
                                              for a, s in zip(basliklar, matris)], H2_CIKTI)
        print(matris)


def ezik_derece():
    # Ne yapar: Testte ezik içeren kolileri, onaylı koli kutularıyla (birlesik_temiz) ölçer.
    # Neden ayrı: Bu görüntülerin koli kutuları sonradan eklendi; eşik onlarla seçilmedi, %80'e katılmaz.
    satirlar = [olc(k, sistem_maskesi(k)) for k in kolileri_yukle(TAM_VERI, "test") if "ezik" in k["turler"]]
    csv_yaz("test_ezik_derece.csv", satirlar)
    for s in satirlar:
        print(s)
    print(ozet(satirlar), "görüntü:", len({s["ad"] for s in satirlar}))
    print(hs.karisiklik_matrisi(satirlar))


def main():
    ayrac = argparse.ArgumentParser(description="Final raporu ek ölçümleri")
    ayrac.add_argument("olcum", choices=["maske-iou", "temel", "ablasyon", "ezik-kaynak", "ezik-derece"])
    ayrac.add_argument("--bolum", default="test", choices=["train", "valid", "test"], help="yalnız ezik-kaynak için")
    arg = ayrac.parse_args()
    if arg.olcum == "ezik-kaynak":
        ezik_kaynak(arg.bolum)
        return
    {"maske-iou": maske_iou_olc, "temel": temel_yontemler, "ablasyon": ablasyon, "ezik-derece": ezik_derece}[arg.olcum]()


if __name__ == "__main__":
    main()
