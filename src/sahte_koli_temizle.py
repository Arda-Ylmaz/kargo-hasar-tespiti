"""
Sahte koli etiketlerini temizler (etiket gürültüsü düzeltmesi).

Sorun: Ham kargo-ana-set (Roboflow) verisinde her hasar için, çokgenin yanında aynı koordinatlarda
bir "Tear" ve bir "parcel" dikdörtgeni var. birlestir.py "parcel" -> koli eşlediği için bu dikdörtgenler,
hasarlı ana kolinin İÇİNDE hasar boyutlu "koli" kutularına dönüştü. Hasar bu kutuyu neredeyse tamamen
kapladığından gerçek derece hep "ağır" çıkıyor; model de koliyi yanlış öğreniyor.

Kural (üçü birden): bir koli kutusu
  1) bir hasar kutusuyla IoU >= SAHTE_IOU_ESIGI,
  2) kendisinden en az EV_SAHIBI_ALAN_KATI kat büyük başka bir koli var,
  3) alanının en az ICERILME_ESIGI kadarı o büyük kolinin içinde
ise sahtedir ve silinir. 2) ve 3) gerçek koliyi korur: ıslaklık kolinin tamamını kaplayınca hasar kutusu
ile koli kutusu aynı olur, ama o kolinin etrafında daha büyük bir koli yoktur.

Kaynak klasöre DOKUNULMAZ: etiketlerin yedeği alınır, temiz kopya ayrı klasöre yazılır.
Görüntüler ve bölme (train/valid/test) aynen kopyalanır; yalnızca etiketler değişir.

Kullanım:
  python src/sahte_koli_temizle.py                  # birlesik_tam -> birlesik_temiz, birlesik -> birlesik_h3_temiz
  python src/sahte_koli_temizle.py --kuru           # sadece say, hiçbir şey yazma

Teori: kavram_rehberi.md bölüm 9d (etiket gürültüsü / veri kalitesi denetimi)
"""

import argparse
import os
import shutil
from datetime import date

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(PROJE_KOKU, "veri")

# Kaynak -> temiz hedef. birlesik_tam: eğitim verisi; birlesik: H3 değerlendirmesi (çokgenler burada)
KAYNAK_HEDEF = [("birlesik_tam", "birlesik_temiz"), ("birlesik", "birlesik_h3_temiz")]
BOLUMLER = ["train", "valid", "test"]
YEDEK_KLASORU = os.path.join(VERI, "yedek")

KOLI_SINIF_NO = 0

# Ne yapar: Koli kutusu bir hasar kutusuyla en az bu IoU'da örtüşürse "hasarla aynı kutu" sayılır.
# Neden 0,8: Sahte kutular ham veride hasar dikdörtgeninin kopyası; ölçülen IoU'ları ≥ 0,9 kümeleniyor.
SAHTE_IOU_ESIGI = 0.8

# Ne yapar: Sahte sayılmak için görüntüde bu kat daha büyük bir "ev sahibi" koli olmalı.
# Neden 2: Aynı koli iki kez etiketlendiğinde iki kopya birbirini silmesin (ilk taslakta 2 gerçek koli siliniyordu).
EV_SAHIBI_ALAN_KATI = 2.0

# Ne yapar: Kutunun alanının en az bu kadarı ev sahibi kolinin içinde olmalı.
# Neden 0,5: Ana kolinin kenarından taşan sahte kutular da yakalansın (%90 şartı bunları kaçırıyordu).
ICERILME_ESIGI = 0.5


# ----------------------------------------------------------------------------
# KUTU YARDIMCILARI (normalize koordinat; IoU ölçekten bağımsız olduğu için piksele çevirmeye gerek yok)
# ----------------------------------------------------------------------------
def satir_kutusu(satir):
    # Ne yapar: "sınıf xc yc w h" satırını (sınıf, (x1, y1, x2, y2)) yapar; bozuk satırda None.
    parca = satir.split()
    if len(parca) != 5:
        return None
    xc, yc, w, h = (float(p) for p in parca[1:])
    return int(parca[0]), (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)


def alan(k):
    return (k[2] - k[0]) * (k[3] - k[1])


def kesisim_alani(a, b):
    genislik = min(a[2], b[2]) - max(a[0], b[0])
    yukseklik = min(a[3], b[3]) - max(a[1], b[1])
    return max(genislik, 0) * max(yukseklik, 0)


def iou(a, b):
    k = kesisim_alani(a, b)
    return k / (alan(a) + alan(b) - k) if k else 0.0


def sahte_mi(koli, koliler, hasarlar):
    # Ne yapar: Üç koşulu sırayla kontrol eder (modül açıklamasındaki kural).
    hasarla_ayni = any(iou(koli, h) >= SAHTE_IOU_ESIGI for h in hasarlar)
    ev_sahibi_var = any(alan(o) >= EV_SAHIBI_ALAN_KATI * alan(koli)
                        and kesisim_alani(koli, o) >= ICERILME_ESIGI * alan(koli)
                        for o in koliler if o is not koli)
    return hasarla_ayni and ev_sahibi_var


# ----------------------------------------------------------------------------
# DOSYA BAŞINA TEMİZLİK
# ----------------------------------------------------------------------------
def dosyayi_temizle(satirlar):
    # Ne yapar: Etiket satırlarından sahte koli satırlarını çıkarır. Dönüş: (kalan satırlar, silinen sayısı).
    # Neden satır bazında: Diğer satırlar (hasarlar, gerçek koliler) bayt bayt aynen kalsın.
    kutular = [satir_kutusu(s) for s in satirlar]
    koliler = [k[1] for k in kutular if k and k[0] == KOLI_SINIF_NO]
    hasarlar = [k[1] for k in kutular if k and k[0] != KOLI_SINIF_NO]
    kalan, silinen = [], 0
    for satir, kutu in zip(satirlar, kutular):
        if kutu and kutu[0] == KOLI_SINIF_NO and sahte_mi(kutu[1], koliler, hasarlar):
            silinen += 1
            continue
        kalan.append(satir)
    return kalan, silinen


def kolisiz_mi(satirlar):
    # Ne yapar: Hasarı olup hiç kolisi kalmayan dosyayı yakalar (gerçek koli silinmiş olabilir uyarısı).
    siniflar = {k[0] for k in map(satir_kutusu, satirlar) if k}
    return bool(siniflar - {KOLI_SINIF_NO}) and KOLI_SINIF_NO not in siniflar


def yedekle(kaynak):
    # Ne yapar: Kaynağın etiket klasörlerini tarihli yedek klasörüne kopyalar (görüntüler değişmediği için yedeklenmez).
    hedef = os.path.join(YEDEK_KLASORU, f"{kaynak}_etiketler_{date.today():%Y%m%d}")
    for bolum in BOLUMLER:
        etiketler = os.path.join(VERI, kaynak, bolum, "labels")
        if os.path.isdir(etiketler) and not os.path.exists(os.path.join(hedef, bolum)):
            shutil.copytree(etiketler, os.path.join(hedef, bolum))
    return hedef


def kumeyi_temizle(kaynak, hedef, kuru):
    # Ne yapar: Bir veri kümesini bölüm bölüm temizler; görüntüleri ve diğer dosyaları aynen kopyalar.
    print(f"\n{kaynak} -> {hedef}")
    if not kuru:
        print(f"  etiket yedeği: {yedekle(kaynak)}")
        shutil.copytree(os.path.join(VERI, kaynak), os.path.join(VERI, hedef), dirs_exist_ok=True)
    for bolum in BOLUMLER:
        klasor = os.path.join(VERI, kaynak, bolum, "labels")
        silinen = etkilenen = kolisiz = 0
        for dosya in sorted(os.listdir(klasor)):
            with open(os.path.join(klasor, dosya), encoding="utf-8") as f:
                satirlar = f.read().splitlines()
            kalan, n = dosyayi_temizle(satirlar)
            silinen += n
            etkilenen += n > 0
            kolisiz += kolisiz_mi(kalan) and not kolisiz_mi(satirlar)
            if n and not kuru:
                with open(os.path.join(VERI, hedef, bolum, "labels", dosya), "w", encoding="utf-8") as f:
                    f.write("\n".join(kalan) + ("\n" if kalan else ""))
        print(f"  {bolum:5}: silinen koli {silinen:3}  etkilenen görüntü {etkilenen:3}  temizlik yüzünden kolisiz kalan {kolisiz}")


def data_yaml_yaz(hedef):
    # Ne yapar: Temiz klasöre, kendi yolunu gösteren data.yaml yazar (YOLO doğrulaması bu dosyayı okur).
    # Neden yeniden yazılıyor: Kopyalanan dosya eski klasörü gösterir; birlesik_tam'da hiç yoktur.
    yol = os.path.join(VERI, hedef, "data.yaml")
    satirlar = [f"path: {os.path.join(VERI, hedef).replace(os.sep, '/')}",
                "train: train/images", "val: valid/images", "test: test/images",
                "nc: 4", "names:", "- koli", "- ezik", "- yirtik", "- islak"]
    with open(yol, "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")


def main():
    ayrac = argparse.ArgumentParser(description="Sahte koli etiketlerini temizle")
    ayrac.add_argument("--kuru", action="store_true", help="yalnızca say, dosya yazma")
    arg = ayrac.parse_args()
    for kaynak, hedef in KAYNAK_HEDEF:
        kumeyi_temizle(kaynak, hedef, arg.kuru)
        if not arg.kuru:
            data_yaml_yaz(hedef)


if __name__ == "__main__":
    main()
