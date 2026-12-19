"""
Üç Roboflow kümesini (veri/ham/) tek bir YOLOv8 veri kümesinde birleştirir (veri/birlesik/).

Adımlar:
  1. Her kümeyi oku, sınıf adlarını bizim 4 sınıfa eşle, gereksiz sınıfları at.
  2. Çokgen etiketleri kutuya çevir (çokgenin aslını H3 için ayrıca sakla).
  3. Aynı fotoğrafın farklı kümelerdeki kopyalarını ayıkla (veri sızıntısını önler).
  4. Bozuk görüntüleri ele (okunamayan, yapay siyah bloklu, elle listelenen).
  5. Benzer görüntüleri (video kareleri, kırpılmış kopyalar) sahne gruplarında topla.
  6. Grup bazlı tabakalı bölme: %70 train / %20 valid / %10 test.
  7. Koli etiketi eksik görüntüleri ayrı klasöre koy (yarı otomatik etiketleme için).
  8. data.yaml ve sınıf dağılım tablosunu yaz.

Çalıştırma (proje klasöründen):  python src/birlestir.py
"""

import os
import re
import random
import shutil
from collections import Counter, defaultdict

import cv2
import yaml

from goruntu_kontrol import goruntu_oku, yapay_blok_var_mi, fark_karmasi, benzer_gruplar

# ----------------------------------------------------------------------------
# SABİTLER (sihirli sayı yok: değiştirmek istersen sadece burayı değiştir)
# ----------------------------------------------------------------------------
PROJE_KLASORU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAM_KLASOR = os.path.join(PROJE_KLASORU, "veri", "ham")
CIKIS_KLASOR = os.path.join(PROJE_KLASORU, "veri", "birlesik")
ELLE_ELENENLER_DOSYASI = os.path.join(PROJE_KLASORU, "veri", "elle_elenenler.txt")

# Parmak izleri arasındaki Hamming uzaklığı bu değer veya altındaysa "aynı sahne" sayılır.
# 8: büyük gruplar tek kaynaktan geliyor; 10'da ilgisiz görüntüler karışmaya başladı (04.12.2026 incelemesi).
BENZERLIK_ESIGI = 8

# Modelin öğreneceği sınıflar; listedeki sıra = sınıf numarası (0, 1, 2, 3)
HEDEF_SINIFLAR = ["koli", "ezik", "yirtik", "islak"]

# Kaynak kümedeki ad -> bizim sınıf adı. Burada OLMAYAN sınıflar atılır (hole, open...).
# DİKKAT (18.12.2026'da bulundu): kargo-ana-set'te her hasar için, çokgenin yanında aynı koordinatlarda
#   bir "parcel" dikdörtgeni de var. "parcel" -> koli eşlemesi bu yüzden hasarlı kolinin İÇİNDE hasar
#   boyutlu sahte koli kutuları üretir (238 kutu, 128 görüntü). Eşleme değiştirilmedi; sahte kutular
#   sonradan src/sahte_koli_temizle.py ile ayıklanır (veri/birlesik_temiz, veri/birlesik_h3_temiz).
SINIF_ESLEME = {
    "parcel": "koli", "box": "koli", "BOX": "koli", "Normal": "koli",
    "dent": "ezik", "Dent": "ezik", "crushed": "ezik",
    "Tear": "yirtik", "tear-ripped": "yirtik",
    "Wet": "islak",
}

# Kopya görüntü bulununca eşitlik durumunda hangi kümenin kopyası tutulsun?
# Ana küme önce: çokgen etiketli ve koli etiketleri en eksiksiz olan küme.
KUME_ONCELIGI = ["kargo-ana-set", "kargo-ezik-set", "kargo-hasar"]

# Tabakalı bölmede "en nadir sınıf" sırası (en nadirden en yaygına)
NADIRLIK_SIRASI = ["ezik", "islak", "yirtik", "koli"]

BOLME_ORANLARI = {"train": 0.70, "valid": 0.20, "test": 0.10}
RASTGELE_TOHUM = 42          # aynı tohum -> her çalıştırmada aynı bölme
MIN_COKGEN_NOKTA = 3         # 3'ten az nokta alan kaplamaz -> bozuk etiket
KUTU_SATIR_UZUNLUGU = 5      # "sınıf xc yc w h" = 5 sayı
ROBOFLOW_KOPYA_AYRACI = r"\.rf\."   # "foto_jpg.rf.abc123.jpg" -> özgün ad "foto_jpg"
KAYNAK_BOLUMLER = ["train", "valid", "test"]


# ----------------------------------------------------------------------------
# 1) OKUMA VE ETİKET ÇÖZME
# ----------------------------------------------------------------------------
def cokgenden_kutuya(noktalar):
    # Ne yapar: Çokgeni çevreleyen en küçük dikdörtgeni (xc, yc, w, h) bulur.
    # Neden burada: YOLO tespit modeli kutu ister; çokgenin min/max noktaları kutunun kenarlarıdır.
    xler = noktalar[0::2]   # çift sıradakiler x
    yler = noktalar[1::2]   # tek sıradakiler y
    x_min, x_max = min(xler), max(xler)
    y_min, y_max = min(yler), max(yler)
    return ((x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min)


def satiri_coz(satir, kaynak_isimler, cokgen_kumesi):
    # Ne yapar: Bir etiket satırını okur -> (sınıf_adı, kutu, çokgen) ya da atılma nedeni (metin).
    # Neden burada: Kümeler kutu VE çokgen biçimini karışık kullanıyor; ikisini tek yerde ele alıyoruz.
    sayilar = satir.split()
    kaynak_ad = kaynak_isimler[int(sayilar[0])]
    hedef_ad = SINIF_ESLEME.get(kaynak_ad)
    if hedef_ad is None:
        return "atilan_sinif"

    koordinatlar = [float(s) for s in sayilar[1:]]
    if not cokgen_kumesi:
        return (hedef_ad, tuple(koordinatlar), None)

    # Çokgen kümesinde 5 sayılı satır kutu DEĞİL, 2 noktalı (alansız) bozuk çokgendir.
    if len(koordinatlar) < 2 * MIN_COKGEN_NOKTA:
        return "bozuk_cokgen"
    return (hedef_ad, cokgenden_kutuya(koordinatlar), koordinatlar)


def cokgen_kumesi_mi(etiket_klasorleri):
    # Ne yapar: Kümede 5'ten uzun satır varsa küme çokgen etiketlidir.
    # Neden burada: 2 noktalı bozuk çokgen ile kutu satırı aynı uzunlukta (5 sayı);
    #               ikisini ayırt etmenin yolu kümenin genel biçimine bakmaktır.
    for klasor in etiket_klasorleri:
        for dosya in os.listdir(klasor):
            with open(os.path.join(klasor, dosya), encoding="utf-8") as f:
                if any(len(s.split()) > KUTU_SATIR_UZUNLUGU for s in f):
                    return True
    return False


def kumeyi_oku(kume_klasoru, sayac):
    # Ne yapar: Bir Roboflow kümesindeki tüm görüntüleri ve etiketlerini kayıt listesine çevirir.
    kume_adi = os.path.basename(kume_klasoru)
    with open(os.path.join(kume_klasoru, "data.yaml"), encoding="utf-8") as f:
        kaynak_isimler = yaml.safe_load(f)["names"]
    cokgen_kumesi = cokgen_kumesi_mi(
        [os.path.join(kume_klasoru, b, "labels") for b in KAYNAK_BOLUMLER])

    kayitlar = []
    for bolum in KAYNAK_BOLUMLER:
        resim_klasoru = os.path.join(kume_klasoru, bolum, "images")
        etiket_klasoru = os.path.join(kume_klasoru, bolum, "labels")
        for resim_adi in sorted(os.listdir(resim_klasoru)):
            govde = os.path.splitext(resim_adi)[0]
            with open(os.path.join(etiket_klasoru, govde + ".txt"), encoding="utf-8") as f:
                satirlar = [s for s in f if s.strip()]

            etiketler = []
            for satir in satirlar:
                sonuc = satiri_coz(satir, kaynak_isimler, cokgen_kumesi)
                if isinstance(sonuc, str):      # "atilan_sinif" veya "bozuk_cokgen"
                    sayac[sonuc] += 1
                else:
                    etiketler.append(sonuc)

            kayitlar.append({
                "kume": kume_adi,
                "ozgun_ad": re.split(ROBOFLOW_KOPYA_AYRACI, resim_adi)[0],
                "resim_yolu": os.path.join(resim_klasoru, resim_adi),
                "etiketler": etiketler,
                "bastan_bos": len(satirlar) == 0,   # kaynakta hiç etiketi yoktu (arka plan örneği)
            })
    return kayitlar


def siniflari(kayit):
    return {etiket[0] for etiket in kayit["etiketler"]}


# ----------------------------------------------------------------------------
# 2) TEKRARLI GÖRÜNTÜLERİ AYIKLAMA
# ----------------------------------------------------------------------------
def kume_sirasi(kayit):
    for i, onek in enumerate(KUME_ONCELIGI):
        if kayit["kume"].startswith(onek):
            return i
    return len(KUME_ONCELIGI)


def tekrarlari_ayikla(kayitlar, sayac):
    # Ne yapar: Aynı özgün ada sahip kopyalardan yalnızca birini tutar.
    # Neden burada: Kopyalardan biri train'e, diğeri test'e düşerse test sonucu sahte yüksek çıkar
    #               (veri sızıntısı). Bölmeden ÖNCE yapılmalı.
    # Hangisi tutulur: En çok farklı hedef sınıf içeren; eşitse KUME_ONCELIGI'nde önde olan.
    gruplar = defaultdict(list)
    for kayit in kayitlar:
        gruplar[kayit["ozgun_ad"]].append(kayit)

    tutulan = []
    for kopyalar in gruplar.values():
        kopyalar.sort(key=lambda k: (-len(siniflari(k)), kume_sirasi(k)))
        tutulan.append(kopyalar[0])
        sayac["ayiklanan_kopya"] += len(kopyalar) - 1
    return tutulan


# ----------------------------------------------------------------------------
# 3) BOZUK GÖRÜNTÜLERİ ELEME (OpenCV)
# ----------------------------------------------------------------------------
def elle_elenenleri_oku():
    # Dosyadaki her satırın ilk kelimesi özgün addır; "#" sonrası açıklamadır.
    adlar = set()
    if os.path.exists(ELLE_ELENENLER_DOSYASI):
        with open(ELLE_ELENENLER_DOSYASI, encoding="utf-8") as f:
            for satir in f:
                satir = satir.split("#")[0].strip()
                if satir:
                    adlar.add(satir)
    return adlar


def bozuklari_ele(kayitlar, sayac):
    # Ne yapar: Okunamayan, yapay siyah bloklu ve elle listelenen görüntüleri atar;
    #           kalanların parmak izini (dHash) kaydeder.
    # Neden burada: Bölmeden ÖNCE yapılmalı; yoksa bozuk görüntü test'e düşüp sonucu bozar.
    elle = elle_elenenleri_oku()
    kalan = []
    for kayit in kayitlar:
        if kayit["ozgun_ad"] in elle:
            sayac["elenen_elle_liste"] += 1
            continue
        renkli = goruntu_oku(kayit["resim_yolu"])
        if renkli is None:
            sayac["elenen_okunamayan"] += 1
            continue
        gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
        if yapay_blok_var_mi(gri):
            sayac["elenen_yapay_blok"] += 1
            continue
        kayit["karma"] = fark_karmasi(gri)
        kalan.append(kayit)
    return kalan


def sahne_gruplarini_olustur(kayitlar, sayac):
    # Ne yapar: Parmak izi birbirine yakın görüntüleri aynı sahne grubunda toplar.
    # Neden burada: Aynı sahnenin kareleri hem train'de hem test'te olursa model sahneyi
    #               ezberler, test başarısı sahte yüksek çıkar. Grup bölünmez birim olur.
    numaralar = benzer_gruplar([k["karma"] for k in kayitlar], BENZERLIK_ESIGI)
    gruplar = defaultdict(list)
    for kayit, no in zip(kayitlar, numaralar):
        gruplar[no].append(kayit)
    gruplar = list(gruplar.values())

    cok_uyeli = [g for g in gruplar if len(g) > 1]
    sayac["sahne_grubu_2+_goruntulu"] = len(cok_uyeli)
    sayac["sahne_grubundaki_goruntu"] = sum(len(g) for g in cok_uyeli)
    sayac["en_buyuk_sahne_grubu"] = max(len(g) for g in gruplar)
    return gruplar


# ----------------------------------------------------------------------------
# 4) GRUP BAZLI TABAKALI BÖLME
# ----------------------------------------------------------------------------
def tabaka_anahtari(grup):
    # Ne yapar: Gruptaki en nadir sınıfı döndürür (ezik varsa "ezik", yoksa ıslak...).
    # Neden burada: Grupları bu anahtara göre ayırıp her birini ayrı bölünce,
    #               nadir sınıflar da her bölüme (özellikle test'e) düşer.
    mevcut = set()
    for kayit in grup:
        mevcut |= siniflari(kayit)
    for sinif in NADIRLIK_SIRASI:
        if sinif in mevcut:
            return sinif
    return "etiketsiz"


def tabakali_bol(gruplar):
    # Ne yapar: Her tabakada grupları karıştırır, büyükten küçüğe her grubu
    #           "hedef oranına en uzak kalan" bölüme verir.
    # Neden böyle: Bir grup bölünemediği için oranlar tam %70/20/10 tutmayabilir; bu yöntem
    #              grupları bölmeden oranlara olabildiğince yaklaşır.
    tabakalar = defaultdict(list)
    for grup in gruplar:
        tabakalar[tabaka_anahtari(grup)].append(grup)

    rastgele = random.Random(RASTGELE_TOHUM)
    for anahtar in sorted(tabakalar):
        tabaka = sorted(tabakalar[anahtar], key=lambda g: min(k["ozgun_ad"] for k in g))  # sabit başlangıç sırası
        rastgele.shuffle(tabaka)
        tabaka.sort(key=len, reverse=True)      # büyük gruplar önce yerleşsin (eşit boyda karışık sıra korunur)

        toplam = sum(len(g) for g in tabaka)
        dolu = {bolum: 0 for bolum in BOLME_ORANLARI}
        for grup in tabaka:
            bolum = max(BOLME_ORANLARI, key=lambda b: BOLME_ORANLARI[b] * toplam - dolu[b])
            for kayit in grup:
                kayit["bolum"] = bolum
            dolu[bolum] += len(grup)


# ----------------------------------------------------------------------------
# 5) YAZMA
# ----------------------------------------------------------------------------
def koli_eksik_mi(kayit):
    # Koli etiketi yok AMA görüntü kaynakta boş değildi -> içinde etiketlenmemiş koli var.
    # (Kaynakta baştan boş olanlar gerçek arka plan örneğidir, ana kümede kalır.)
    return "koli" not in siniflari(kayit) and not kayit["bastan_bos"]


def kayit_yaz(kayit):
    # Ne yapar: Görüntüyü kopyalar, kutu etiketlerini YOLO biçiminde, çokgenleri ayrıca yazar.
    kisa_kume = kayit["kume"].split(".")[0]                  # "kargo-ana-set"
    yeni_ad = f"{kisa_kume}__{kayit['ozgun_ad']}"            # kümeler arası ad çakışmasını önler
    ust = os.path.join(CIKIS_KLASOR, "koli_eksik") if koli_eksik_mi(kayit) else CIKIS_KLASOR

    resim_hedef = os.path.join(ust, kayit["bolum"], "images")
    etiket_hedef = os.path.join(ust, kayit["bolum"], "labels")
    os.makedirs(resim_hedef, exist_ok=True)
    os.makedirs(etiket_hedef, exist_ok=True)

    uzanti = os.path.splitext(kayit["resim_yolu"])[1]
    shutil.copy2(kayit["resim_yolu"], os.path.join(resim_hedef, yeni_ad + uzanti))

    with open(os.path.join(etiket_hedef, yeni_ad + ".txt"), "w", encoding="utf-8") as f:
        for ad, kutu, _ in kayit["etiketler"]:
            f.write(f"{HEDEF_SINIFLAR.index(ad)} " + " ".join(f"{v:.6f}" for v in kutu) + "\n")

    # H3 için çokgen maskeleri (yalnızca çokgeni olan görüntüler)
    cokgenler = [(ad, c) for ad, _, c in kayit["etiketler"] if c is not None]
    if cokgenler:
        cokgen_hedef = os.path.join(CIKIS_KLASOR, "cokgen", kayit["bolum"])
        os.makedirs(cokgen_hedef, exist_ok=True)
        with open(os.path.join(cokgen_hedef, yeni_ad + ".txt"), "w", encoding="utf-8") as f:
            for ad, c in cokgenler:
                f.write(f"{HEDEF_SINIFLAR.index(ad)} " + " ".join(f"{v:.6f}" for v in c) + "\n")


def data_yaml_yaz():
    # Ultralytics'in okuyacağı veri tanımı (yalnızca koli etiketi tam olan görüntüler)
    icerik = {
        "path": CIKIS_KLASOR.replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(HEDEF_SINIFLAR),
        "names": HEDEF_SINIFLAR,
    }
    with open(os.path.join(CIKIS_KLASOR, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(icerik, f, allow_unicode=True, sort_keys=False)


def dagilim_raporu(kayitlar, sayac):
    # Ne yapar: Her bölümde her sınıftan kaç görüntü / nesne olduğunu tablo olarak üretir.
    satirlar = ["# Birleşik veri kümesi — sınıf dağılımı", "",
                "Üretildi: `python src/birlestir.py` (tohum = %d)" % RASTGELE_TOHUM, ""]
    for baslik, filtre in [("Eğitime hazır (koli etiketi tam)", lambda k: not koli_eksik_mi(k)),
                           ("koli_eksik/ (yarı otomatik etiketlenecek)", koli_eksik_mi)]:
        satirlar += [f"## {baslik}", "",
                     "| Bölüm | Görüntü | " + " | ".join(f"{s} (görüntü / nesne)" for s in HEDEF_SINIFLAR) + " |",
                     "|---|---|" + "---|" * len(HEDEF_SINIFLAR)]
        for bolum in BOLME_ORANLARI:
            secilen = [k for k in kayitlar if k["bolum"] == bolum and filtre(k)]
            hucreler = []
            for s in HEDEF_SINIFLAR:
                n_goruntu = sum(1 for k in secilen if s in siniflari(k))
                n_nesne = sum(1 for k in secilen for e in k["etiketler"] if e[0] == s)
                hucreler.append(f"{n_goruntu} / {n_nesne}")
            satirlar.append(f"| {bolum} | {len(secilen)} | " + " | ".join(hucreler) + " |")
        satirlar.append("")

    satirlar += ["## Temizlik özeti", ""] + [f"- {ad}: {n}" for ad, n in sorted(sayac.items())]
    metin = "\n".join(satirlar) + "\n"
    with open(os.path.join(CIKIS_KLASOR, "dagilim.md"), "w", encoding="utf-8") as f:
        f.write(metin)
    return metin


# ----------------------------------------------------------------------------
# ANA AKIŞ
# ----------------------------------------------------------------------------
def main():
    if os.path.exists(CIKIS_KLASOR):
        # Eski çıktıyla karışmasın diye her çalıştırmada sıfırdan üret
        shutil.rmtree(CIKIS_KLASOR)

    sayac = Counter()
    kayitlar = []
    for kume in sorted(os.listdir(HAM_KLASOR)):
        kume_yolu = os.path.join(HAM_KLASOR, kume)
        if os.path.isdir(kume_yolu):
            kayitlar += kumeyi_oku(kume_yolu, sayac)
    sayac["okunan_goruntu"] = len(kayitlar)

    kayitlar = tekrarlari_ayikla(kayitlar, sayac)
    kayitlar = bozuklari_ele(kayitlar, sayac)
    gruplar = sahne_gruplarini_olustur(kayitlar, sayac)
    tabakali_bol(gruplar)
    for kayit in kayitlar:
        kayit_yaz(kayit)
    sayac["koli_eksik_goruntu"] = sum(1 for k in kayitlar if koli_eksik_mi(k))
    sayac["egitime_hazir_goruntu"] = len(kayitlar) - sayac["koli_eksik_goruntu"]

    data_yaml_yaz()
    print(dagilim_raporu(kayitlar, sayac))


if __name__ == "__main__":
    main()
