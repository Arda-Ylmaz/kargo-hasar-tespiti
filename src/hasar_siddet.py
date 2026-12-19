"""
H3 — Hasar şiddeti: HSV + eşikleme (global; Otsu karşılaştırma) + morfoloji ile hasar oranı ve derece.

Akış (her koli için):
  1. Görüntüyü HSV'ye çevir, V (parlaklık) kanalını al.
  2. Sağlam karton referansı: koli kutusunun, hasar kutularının DIŞINDA kalan kısmının medyan V'si.
  3. Her hasar kutusunda: Gauss filtresi -> fark = |V - V_ref| -> eşik (global; Otsu karşılaştırma için) -> ikili maske.
  4. Açma (gürültü sil) + kapama (delik doldur).
  5. Tüm hasar maskelerini koli boyutunda tek maskede birleştir (çakışan kutular iki kez sayılmasın).
  6. Oran = hasarlı piksel / koli kutusu alanı -> hafif / orta / ağır (kural, model değil).

Doğrulama: verideki çokgen maskelerden "gerçek oran" hesaplanır ve sistemin oranı ile karşılaştırılır.

Kullanım:
  python src/hasar_siddet.py --bolum test               # oranlar + uyum + karışıklık matrisi
  python src/hasar_siddet.py --bolum test --ornek 6     # ayrıca 6 görüntünün ara adımlarını kaydet
  python src/hasar_siddet.py --kalibre                  # eşik yöntemlerini train+valid üzerinde karşılaştır
  python src/hasar_siddet.py --bolum test --yontem otsu # Otsu ile aynı değerlendirme

Teori: kavram_rehberi.md bölüm 2 (HSV), 4 (filtre), 5 (Otsu), 6 (morfoloji), 8 (şiddet)
"""

import argparse
import csv
import os

import cv2
import numpy as np

from goruntu_kontrol import goruntu_oku

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Temiz etiketler: sahte "parcel" koli kutuları ayıklanmış kopya (src/sahte_koli_temizle.py).
# Eski (kirli) etiketlerle ölçmek için: --veri birlesik
VARSAYILAN_VERI = "birlesik_h3_temiz"
VERI_KLASORU = os.path.join(PROJE_KOKU, "veri", VARSAYILAN_VERI)
CIKTI_KLASORU = os.path.join(PROJE_KOKU, "sonuclar", "h3")

SINIF_ADLARI = ["koli", "ezik", "yirtik", "islak"]
KOLI_SINIF_NO = 0

# Ön işleme
GAUSS_KERNEL = 5                # 5x5 Gauss: karton dokusunu yumuşatır, kenarları fazla bozmaz (tek sayı -> merkez piksel var)

# Eşikleme
ESIK_YONTEMI = "global"         # "global" (seçilen) veya "otsu" (karşılaştırma). Gerekçe: kavram_rehberi.md §8b
# |V - V_ref| > T -> hasar. Neden 30: temiz etiketlerle train+valid kalibrasyonunda en iyi (%80,6; valid tek başına %76,6).
#   Kirli etiketlerde 15 seçilmişti: sahte "koli" kutuları hasarın kendisi olduğu için küçük eşik orada avantajlıydı.
GLOBAL_ESIK = 30
MIN_REFERANS_ORANI = 0.05       # hasarsız kısım koli alanının %5'inden azsa referans = tüm koli medyanı

# Morfoloji
ACMA_KERNEL = 5                 # 5x5 elips: daha küçük noktalar (doku, baskı) silinir
KAPAMA_KERNEL = 9               # 9x9 elips: ıslak lekenin içindeki küçük açık boşluklar dolar

# Şiddet eşikleri (proje_detay.md §3) — yüzde
HAFIF_UST_SINIR = 10.0          # oran < %10  -> hafif
ORTA_UST_SINIR = 30.0           # %10 - %30   -> orta, üstü -> ağır

# Kalibrasyonda denenecek global eşikler
KALIBRASYON_ADAYLARI = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

DERECELER = ["hafif", "orta", "agir"]


# ----------------------------------------------------------------------------
# ETİKET OKUMA
# ----------------------------------------------------------------------------
def kutulari_oku(etiket_yolu, genislik, yukseklik):
    # Ne yapar: YOLO etiket dosyasını okur; her satırı (sınıf, x1, y1, x2, y2) piksel kutusuna çevirir.
    # Neden: YOLO merkez + genişlik/yükseklik verir ve 0–1 arası oranlar kullanır; kırpmak için piksel köşe gerekir.
    kutular = []
    with open(etiket_yolu, encoding="utf-8") as f:
        for satir in f:
            parca = satir.split()
            if len(parca) != 5:
                continue
            sinif = int(parca[0])
            xc, yc, w, h = (float(p) for p in parca[1:])
            x1 = int(round((xc - w / 2) * genislik))
            y1 = int(round((yc - h / 2) * yukseklik))
            x2 = int(round((xc + w / 2) * genislik))
            y2 = int(round((yc + h / 2) * yukseklik))
            kutular.append((sinif, max(x1, 0), max(y1, 0), min(x2, genislik), min(y2, yukseklik)))
    return kutular


def cokgen_maskesi(cokgen_yolu, genislik, yukseklik):
    # Ne yapar: Hasar çokgenlerini (ezik/yırtık/ıslak) tek bir görüntü boyutlu ikili maskeye çizer.
    # Neden: Bu maske hasarın GERÇEK pikselleridir; sistemin maskesini bununla karşılaştırırız.
    maske = np.zeros((yukseklik, genislik), dtype=np.uint8)
    with open(cokgen_yolu, encoding="utf-8") as f:
        for satir in f:
            parca = satir.split()
            if int(parca[0]) == KOLI_SINIF_NO:
                continue
            sayilar = np.array([float(p) for p in parca[1:]], dtype=np.float32).reshape(-1, 2)
            noktalar = np.round(sayilar * [genislik, yukseklik]).astype(np.int32)
            cv2.fillPoly(maske, [noktalar], 1)
    return maske


# ----------------------------------------------------------------------------
# KOLİ - HASAR EŞLEŞTİRME
# ----------------------------------------------------------------------------
def kesisim(a, b):
    # Ne yapar: İki kutunun (x1, y1, x2, y2) kesişim kutusunu döner; kesişmiyorsa None.
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def alan(kutu):
    return (kutu[2] - kutu[0]) * (kutu[3] - kutu[1])


def hasarlari_kolilere_ata(kutular):
    # Ne yapar: Her hasar kutusunu, en çok örtüştüğü koliye bağlar.
    # Neden: Bir fotoğrafta birden fazla koli olabilir; oran her koli için ayrı hesaplanır.
    koliler = [k[1:] for k in kutular if k[0] == KOLI_SINIF_NO]
    atama = {i: [] for i in range(len(koliler))}
    for sinif, *kutu in kutular:
        if sinif == KOLI_SINIF_NO:
            continue
        en_iyi, en_iyi_ortusme = None, 0
        for i, koli in enumerate(koliler):
            k = kesisim(kutu, koli)
            if k is not None and alan(k) > en_iyi_ortusme:
                en_iyi, en_iyi_ortusme = i, alan(k)
        if en_iyi is not None:
            atama[en_iyi].append((sinif, *kesisim(kutu, koliler[en_iyi])))   # koli dışına taşan kısım kesilir
    return koliler, atama


# ----------------------------------------------------------------------------
# GÖRÜNTÜ İŞLEME ADIMLARI
# ----------------------------------------------------------------------------
def parlaklik_kanali(goruntu):
    # Ne yapar: BGR -> HSV dönüşümü yapar, V (parlaklık) kanalını Gauss filtresiyle yumuşatıp döner.
    # Neden V: Islaklık koyulaşma, yırtık açık/koyu iç yüzey demektir -> ikisi de parlaklık farkıdır.
    # Neden Gauss: Karton dokusu ve kamera gürültüsü eşiklemede sahte hasar noktası üretmesin.
    hsv = cv2.cvtColor(goruntu, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    return cv2.GaussianBlur(v, (GAUSS_KERNEL, GAUSS_KERNEL), 0)


def saglam_referans(v, koli, hasarlar):
    # Ne yapar: Koli kutusunun hasar kutuları dışında kalan piksellerinin medyan parlaklığını döner.
    # Neden medyan: Ortalama, kalan küçük leke ve gölgelerden etkilenir; medyan uç değerlere dayanıklıdır.
    x1, y1, x2, y2 = koli
    koli_v = v[y1:y2, x1:x2]
    saglam = np.ones(koli_v.shape, dtype=bool)
    for _, hx1, hy1, hx2, hy2 in hasarlar:
        saglam[hy1 - y1:hy2 - y1, hx1 - x1:hx2 - x1] = False
    if saglam.sum() < MIN_REFERANS_ORANI * saglam.size:
        return float(np.median(koli_v))          # koli neredeyse tamamen hasar kutusuyla kaplı
    return float(np.median(koli_v[saglam]))


def hasar_maskesi(v_kirpik, v_ref, yontem=ESIK_YONTEMI, global_esik=GLOBAL_ESIK):
    # Ne yapar: Hasar kutusundaki her pikselin sağlam kartondan sapmasını eşikleyip ikili maske üretir.
    # Neden |V - V_ref|: Koyulaşan (ıslak) da açılan (yırtık iç yüzey) da "farklı" -> tek eşikle ikisi.
    # Neden V_ref'e göre fark: Işık her fotoğrafta farklı; eşik mutlak parlaklığa değil, aynı
    #   fotoğraftaki sağlam kartona göre konduğu için global eşik de ışığa uyum sağlar.
    # Neden Otsu seçilmedi: Hasar kutusunun ~%70'i zaten hasar; Otsu'nun "iki grup" varsayımı tutmuyor,
    #   eşiği hasarın içine koyup hasar piksellerini ikiye bölüyor (yakalanan hasar ~%41).
    fark = cv2.absdiff(v_kirpik, np.full_like(v_kirpik, int(round(v_ref))))
    if yontem == "otsu":
        esik, _ = cv2.threshold(fark, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        esik = global_esik
    maske = (fark > esik).astype(np.uint8)
    return maske, fark, esik


def morfoloji(maske):
    # Ne yapar: Önce açma (küçük noktaları sil), sonra kapama (bölge içindeki delikleri doldur).
    # Neden bu sıra: Önce kapama yapılsaydı gürültü noktaları birbirine bağlanıp büyüyebilirdi.
    acma_elemani = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ACMA_KERNEL, ACMA_KERNEL))
    kapama_elemani = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KAPAMA_KERNEL, KAPAMA_KERNEL))
    acilmis = cv2.morphologyEx(maske, cv2.MORPH_OPEN, acma_elemani)
    return cv2.morphologyEx(acilmis, cv2.MORPH_CLOSE, kapama_elemani)


def kutu_ara_adimlari(goruntu, kutu, v_ref, yontem=ESIK_YONTEMI, global_esik=GLOBAL_ESIK):
    # Ne yapar: TEK hasar kutusu için ara çıktıları döner: renkli kırpık, ham V, Gauss sonrası V,
    #   |V - V_ref| farkı, eşik maskesi, morfoloji sonrası maske (arayüz / sunum görseli için).
    # Neden ayrı fonksiyon: koli_hasar_orani'nin sonucu değişmesin; burada AYNI adım fonksiyonları
    #   (parlaklik_kanali, hasar_maskesi, morfoloji) çağrılır, yalnızca ara görüntüler saklanır.
    x1, y1, x2, y2 = kutu
    v_ham = cv2.cvtColor(goruntu, cv2.COLOR_BGR2HSV)[:, :, 2]
    v_gauss = parlaklik_kanali(goruntu)[y1:y2, x1:x2]
    ham_maske, fark, esik = hasar_maskesi(v_gauss, v_ref, yontem, global_esik)
    return {"renkli": goruntu[y1:y2, x1:x2], "v": v_ham[y1:y2, x1:x2], "gauss": v_gauss, "fark": fark,
            "esik": esik, "ham": ham_maske, "temiz": morfoloji(ham_maske), "v_ref": v_ref}


def derece(oran_yuzde):
    # Ne yapar: Oranı kural tabanlı eşiklerle dereceye çevirir. (Öğrenen bir model YOK.)
    if oran_yuzde < HAFIF_UST_SINIR:
        return "hafif"
    if oran_yuzde <= ORTA_UST_SINIR:
        return "orta"
    return "agir"


# ----------------------------------------------------------------------------
# KOLİ BAŞINA HESAP
# ----------------------------------------------------------------------------
def koli_hasar_orani(v, koli, hasarlar, yontem=ESIK_YONTEMI, global_esik=GLOBAL_ESIK, v_ref=None):
    # Ne yapar: Bir koli için birleşik hasar maskesini ve hasar oranını (%) hesaplar.
    # Dönüş: oran, koli boyutlu maske, adım adım ara görüntüler (sunum görseli için).
    # v_ref: verilmezse bu hasar kutularının dışından hesaplanır; uçtan uca akış kutuyu küçültünce
    #   referansı orijinal (büyük) kutunun dışından almak için dışarıdan verir.
    x1, y1, x2, y2 = koli
    koli_maskesi = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    if v_ref is None:
        v_ref = saglam_referans(v, koli, hasarlar)
    ara = []
    for sinif, hx1, hy1, hx2, hy2 in hasarlar:
        kirpik = v[hy1:hy2, hx1:hx2]
        ham_maske, fark, esik = hasar_maskesi(kirpik, v_ref, yontem, global_esik)
        temiz_maske = morfoloji(ham_maske)
        # Mantıksal VEYA: iki hasar kutusu çakışırsa aynı piksel bir kez sayılır
        bolge = koli_maskesi[hy1 - y1:hy2 - y1, hx1 - x1:hx2 - x1]
        np.maximum(bolge, temiz_maske, out=bolge)
        ara.append({"sinif": SINIF_ADLARI[sinif], "kutu": (hx1, hy1, hx2, hy2), "fark": fark,
                    "esik": esik, "ham": ham_maske, "temiz": temiz_maske})
    oran = 100.0 * koli_maskesi.sum() / koli_maskesi.size
    return oran, koli_maskesi, v_ref, ara


def gercek_oran(cokgen, koli):
    # Ne yapar: Çokgen maskesinden aynı tanımla (hasarlı piksel / koli kutusu alanı) gerçek oranı bulur.
    # Neden aynı payda: Karşılaştırmada yalnızca eşikleme + morfoloji adımının hatası ölçülsün.
    x1, y1, x2, y2 = koli
    bolge = cokgen[y1:y2, x1:x2]
    return 100.0 * bolge.sum() / bolge.size


# ----------------------------------------------------------------------------
# VERİ KÜMESİ ÜZERİNDE ÇALIŞTIRMA
# ----------------------------------------------------------------------------
def degerlendirilecekler(bolum):
    # Ne yapar: Koli etiketi tam ve hasar çokgeni olan görüntüleri listeler (gerçek oran bilinenler).
    etiket_klasoru = os.path.join(VERI_KLASORU, bolum, "labels")
    resim_klasoru = os.path.join(VERI_KLASORU, bolum, "images")
    cokgen_klasoru = os.path.join(VERI_KLASORU, "cokgen", bolum)
    resimler = {os.path.splitext(a)[0]: a for a in os.listdir(resim_klasoru)}
    liste = []
    for dosya in sorted(os.listdir(etiket_klasoru)):
        ad = os.path.splitext(dosya)[0]
        cokgen_yolu = os.path.join(cokgen_klasoru, dosya)
        if ad not in resimler or not os.path.exists(cokgen_yolu):
            continue
        liste.append((ad, os.path.join(resim_klasoru, resimler[ad]),
                      os.path.join(etiket_klasoru, dosya), cokgen_yolu))
    return liste


def goruntuyu_isle(resim_yolu, etiket_yolu, cokgen_yolu, yontem=ESIK_YONTEMI, global_esik=GLOBAL_ESIK):
    # Ne yapar: Bir görüntüdeki her hasarlı koli için (sistem oranı, gerçek oran, ara adımlar) üretir.
    goruntu = goruntu_oku(resim_yolu)
    if goruntu is None:
        return goruntu, []
    yukseklik, genislik = goruntu.shape[:2]
    kutular = kutulari_oku(etiket_yolu, genislik, yukseklik)
    cokgen = cokgen_maskesi(cokgen_yolu, genislik, yukseklik)
    v = parlaklik_kanali(goruntu)
    koliler, atama = hasarlari_kolilere_ata(kutular)
    sonuclar = []
    for i, koli in enumerate(koliler):
        if not atama[i] or alan(koli) == 0:
            continue                              # hasarsız koli: oran tanımı gereği 0, değerlendirmeye girmez
        oran, maske, v_ref, ara = koli_hasar_orani(v, koli, atama[i], yontem, global_esik)
        sonuclar.append({"koli": koli, "oran": oran, "gercek": gercek_oran(cokgen, koli),
                         "maske": maske, "v_ref": v_ref, "ara": ara,
                         "turler": sorted({a["sinif"] for a in ara})})
    return goruntu, sonuclar


def tum_bolumu_isle(bolum, yontem=ESIK_YONTEMI, global_esik=GLOBAL_ESIK):
    satirlar = []
    for ad, resim, etiket, cokgen in degerlendirilecekler(bolum):
        _, sonuclar = goruntuyu_isle(resim, etiket, cokgen, yontem, global_esik)
        for s in sonuclar:
            satirlar.append({"ad": ad, "turler": "+".join(s["turler"]), "oran": s["oran"],
                             "gercek": s["gercek"], "sistem_derece": derece(s["oran"]),
                             "gercek_derece": derece(s["gercek"])})
    return satirlar


def uyum(satirlar):
    if not satirlar:
        return 0.0
    ayni = sum(s["sistem_derece"] == s["gercek_derece"] for s in satirlar)
    return 100.0 * ayni / len(satirlar)


def karisiklik_matrisi(satirlar):
    # Ne yapar: Satır = gerçek derece, sütun = sistemin derecesi; her hücrede koli sayısı.
    # Neden: Sistem hangi yöne yanılıyor (fazla mı az mı ölçüyor) görülür, eşik buna göre kaydırılır.
    matris = np.zeros((3, 3), dtype=int)
    for s in satirlar:
        matris[DERECELER.index(s["gercek_derece"]), DERECELER.index(s["sistem_derece"])] += 1
    return matris


# ----------------------------------------------------------------------------
# SUNUM GÖRSELİ
# ----------------------------------------------------------------------------
def etiketli(goruntu, yazi):
    # Ne yapar: Görüntünün üstüne başlık şeridi ekler (adım adım panel için).
    serit = np.full((28, goruntu.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(serit, yazi, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([serit, goruntu])


def renkli(tek_kanal):
    return cv2.cvtColor(tek_kanal, cv2.COLOR_GRAY2BGR)


def ara_adim_paneli(goruntu, sonuc, panel_yuksekligi=260):
    # Ne yapar: İlk hasar kutusu için 5 adımı yan yana koyar: kırpık | V | fark | Otsu | morfoloji,
    #   altına da koli üzerinde birleşik maskeyi (kırmızı) ve oranı gösterir.
    a = sonuc["ara"][0]
    hx1, hy1, hx2, hy2 = a["kutu"]
    adimlar = [
        (goruntu[hy1:hy2, hx1:hx2], f"1) {a['sinif']} kutusu"),
        (renkli(cv2.cvtColor(goruntu[hy1:hy2, hx1:hx2], cv2.COLOR_BGR2HSV)[:, :, 2]), "2) HSV - V kanali"),
        (renkli(cv2.normalize(a["fark"], None, 0, 255, cv2.NORM_MINMAX)), f"3) |V - {sonuc['v_ref']:.0f}|"),
        (renkli(a["ham"] * 255), f"4) esik (T={a['esik']:.0f})"),
        (renkli(a["temiz"] * 255), "5) acma + kapama"),
    ]
    paneller = []
    for img, yazi in adimlar:
        olcek = panel_yuksekligi / img.shape[0]
        genislik = max(int(img.shape[1] * olcek), 150)
        paneller.append(etiketli(cv2.resize(img, (genislik, panel_yuksekligi), interpolation=cv2.INTER_NEAREST), yazi))
    ust = np.hstack(paneller)

    x1, y1, x2, y2 = sonuc["koli"]
    koli_img = goruntu[y1:y2, x1:x2].copy()
    koli_img[sonuc["maske"] > 0] = (0.5 * koli_img[sonuc["maske"] > 0] + [0, 0, 127]).astype(np.uint8)
    yazi = (f"6) oran %{sonuc['oran']:.1f} -> {derece(sonuc['oran'])}   "
            f"(cokgen: %{sonuc['gercek']:.1f} -> {derece(sonuc['gercek'])})")
    # Tek ölçek (en-boy oranı korunur): panel genişliğini ve 400 piksel yüksekliği aşmasın
    olcek = min(ust.shape[1] / koli_img.shape[1], 400 / koli_img.shape[0])
    alt = cv2.resize(koli_img, (int(koli_img.shape[1] * olcek), int(koli_img.shape[0] * olcek)))
    if alt.shape[1] != ust.shape[1]:
        alt = cv2.copyMakeBorder(alt, 0, 0, 0, ust.shape[1] - alt.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return np.vstack([ust, etiketli(alt, yazi)])


def goruntu_yaz(yol, goruntu):
    # cv2.imwrite Türkçe yolda çalışmadığı için: önce belleğe kodla, sonra NumPy ile diske yaz
    basarili, baytlar = cv2.imencode(".jpg", goruntu)
    if basarili:
        baytlar.tofile(yol)


def ornekleri_kaydet(bolum, adet):
    # Ne yapar: Farklı türlerden ve derecelerden örnek seçip adım adım panellerini kaydeder.
    klasor = os.path.join(CIKTI_KLASORU, "ornekler")
    os.makedirs(klasor, exist_ok=True)
    gorulen = set()
    kaydedilen = 0
    for ad, resim, etiket, cokgen in degerlendirilecekler(bolum):
        goruntu, sonuclar = goruntuyu_isle(resim, etiket, cokgen)
        for s in sonuclar:
            anahtar = (s["ara"][0]["sinif"], derece(s["oran"]))   # her tür-derece ikilisinden bir örnek
            if anahtar in gorulen:
                continue
            gorulen.add(anahtar)
            goruntu_yaz(os.path.join(klasor, f"{bolum}_{anahtar[0]}_{anahtar[1]}_{ad[:40]}.jpg"),
                        ara_adim_paneli(goruntu, s))
            kaydedilen += 1
            if kaydedilen >= adet:
                return kaydedilen
    return kaydedilen


# ----------------------------------------------------------------------------
# ANA AKIŞ
# ----------------------------------------------------------------------------
def sonuc_yazdir(baslik, satirlar):
    print(f"\n== {baslik}: {len(satirlar)} hasarlı koli ==")
    print(f"Derece uyumu: %{uyum(satirlar):.1f}   (H3 hedefi ≥ %75)")
    if satirlar:
        hata = np.mean([abs(s["oran"] - s["gercek"]) for s in satirlar])
        print(f"Ortalama mutlak oran farkı: {hata:.1f} yüzde puanı")
    print("Karışıklık matrisi (satır = gerçek, sütun = sistem):")
    print("          " + "  ".join(f"{d:>6}" for d in DERECELER))
    for d, satir in zip(DERECELER, karisiklik_matrisi(satirlar)):
        print(f"  {d:>6}  " + "  ".join(f"{n:>6}" for n in satir))


def kalibre_et():
    # Ne yapar: Otsu'yu ve global eşik adaylarını train + valid üzerinde karşılaştırır; test verisine BAKMAZ.
    # Neden: Eşiği testte seçersek test sonucu iyimser çıkar (testi ezberlemiş oluruz).
    adaylar = [("otsu", 0)] + [("global", t) for t in KALIBRASYON_ADAYLARI]
    print("yöntem       uyum(train+valid)   ort. oran farkı")
    for yontem, esik in adaylar:
        satirlar = tum_bolumu_isle("train", yontem, esik) + tum_bolumu_isle("valid", yontem, esik)
        hata = np.mean([abs(s["oran"] - s["gercek"]) for s in satirlar])
        ad = "otsu" if yontem == "otsu" else f"global {esik}"
        print(f"{ad:<10}   %{uyum(satirlar):>16.1f}   {hata:>15.1f}")


def main():
    ayrac = argparse.ArgumentParser(description="H3: hasar oranı ve şiddet derecesi")
    ayrac.add_argument("--bolum", default="test", choices=["train", "valid", "test"])
    ayrac.add_argument("--ornek", type=int, default=0, help="kaydedilecek adım adım örnek sayısı")
    ayrac.add_argument("--kalibre", action="store_true", help="eşik yöntemlerini train+valid'de karşılaştır")
    ayrac.add_argument("--yontem", default=ESIK_YONTEMI, choices=["global", "otsu"])
    ayrac.add_argument("--veri", default=VARSAYILAN_VERI, help="veri/ altındaki klasör (eski etiketler: birlesik)")
    arg = ayrac.parse_args()
    global VERI_KLASORU
    VERI_KLASORU = os.path.join(PROJE_KOKU, "veri", arg.veri)

    if arg.kalibre:
        kalibre_et()
        return

    satirlar = tum_bolumu_isle(arg.bolum, arg.yontem)
    sonuc_yazdir(f"{arg.bolum} ({arg.yontem})", satirlar)

    os.makedirs(CIKTI_KLASORU, exist_ok=True)
    csv_yolu = os.path.join(CIKTI_KLASORU, f"{arg.bolum}_{arg.yontem}_oranlar{'' if arg.veri == VARSAYILAN_VERI else '_' + arg.veri}.csv")
    with open(csv_yolu, "w", newline="", encoding="utf-8-sig") as f:   # -sig: Excel Türkçe karakteri doğru açsın
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), delimiter=";")
        yazici.writeheader()
        for s in satirlar:
            yazici.writerow({**s, "oran": f"{s['oran']:.2f}", "gercek": f"{s['gercek']:.2f}"})
    print(f"\nKoli bazında sonuçlar: {csv_yolu}")

    if arg.ornek:
        n = ornekleri_kaydet(arg.bolum, arg.ornek)
        print(f"{n} adım adım örnek: {os.path.join(CIKTI_KLASORU, 'ornekler')}")


if __name__ == "__main__":
    main()
