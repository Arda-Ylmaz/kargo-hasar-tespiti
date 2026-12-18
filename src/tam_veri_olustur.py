"""
2. eğitim için tam veri kümesi: birlesik/ (koli etiketi tam 892 görüntü) + koli_eksik/ (609 görüntü,
hasar etiketlerine onaylı koli kutuları eklenmiş) -> veri/birlesik_tam/

Neden ayrı klasör: birlestir.py her çalıştırmada veri/birlesik/ klasörünü silip yeniden üretir.
Tam veriyi ayrı tutunca 1. eğitimin verisi bozulmaz, iki eğitim adil karşılaştırılır.

Bölme KORUNUR: koli_eksik/{bolum} -> birlesik_tam/{bolum}. Grup bazlı bölme (benzer kareler aynı
bölümde) birlestir.py'de yapıldığı için yeni bir sızıntı oluşmaz.

Kullanım:   python src/tam_veri_olustur.py          (her çalıştırmada baştan üretir)
"""

import os
import shutil
import zipfile
from collections import Counter

from oneri_kontrol import BOLUMLER, GORUNTU_KLASORU, onay_yolu

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANA_KLASOR = os.path.join(PROJE_KOKU, "veri", "birlesik")               # {bolum}/images, labels
CIKIS_KLASOR = os.path.join(PROJE_KOKU, "veri", "birlesik_tam")
ZIP_YOLU = os.path.join(PROJE_KOKU, "veri", "birlesik_tam.zip")         # Colab'a yüklenecek
HEDEF_SINIFLAR = ["koli", "ezik", "yirtik", "islak"]


def satirlari_oku(yol):
    if not os.path.exists(yol):
        return []
    with open(yol, encoding="utf-8") as f:
        return [s.strip() for s in f if s.strip()]


def kopyala(resim_yolu, satirlar, bolum, sayac):
    # Ne yapar: Görüntüyü ve etiket satırlarını birlesik_tam/{bolum}/ altına yazar, sınıfları sayar.
    ad = os.path.splitext(os.path.basename(resim_yolu))[0]
    shutil.copy2(resim_yolu, os.path.join(CIKIS_KLASOR, bolum, "images"))
    with open(os.path.join(CIKIS_KLASOR, bolum, "labels", ad + ".txt"), "w", encoding="utf-8") as f:
        f.write("".join(s + "\n" for s in satirlar))
    sayac[(bolum, "goruntu")] += 1
    for sinif in {int(s.split()[0]) for s in satirlar}:
        sayac[(bolum, HEDEF_SINIFLAR[sinif])] += 1


def main():
    if os.path.exists(CIKIS_KLASOR):
        shutil.rmtree(CIKIS_KLASOR)              # eski çıktıyla karışmasın
    sayac, eksik = Counter(), []

    for bolum in BOLUMLER:
        for alt in ("images", "labels"):
            os.makedirs(os.path.join(CIKIS_KLASOR, bolum, alt))

        # 1) Koli etiketi zaten tam olan görüntüler: olduğu gibi
        for resim in sorted(os.listdir(os.path.join(ANA_KLASOR, bolum, "images"))):
            ad = os.path.splitext(resim)[0]
            satirlar = satirlari_oku(os.path.join(ANA_KLASOR, bolum, "labels", ad + ".txt"))
            kopyala(os.path.join(ANA_KLASOR, bolum, "images", resim), satirlar, bolum, sayac)

        # 2) koli_eksik görüntüleri: hasar etiketleri + onaylı koli kutuları
        for resim in sorted(os.listdir(os.path.join(GORUNTU_KLASORU, bolum, "images"))):
            ad = os.path.splitext(resim)[0]
            if not os.path.exists(onay_yolu(bolum, ad)):
                eksik.append(f"{bolum}/{ad}")    # henüz kontrol edilmemiş -> veriye alınmaz
                continue
            satirlar = (satirlari_oku(onay_yolu(bolum, ad)) +
                        satirlari_oku(os.path.join(GORUNTU_KLASORU, bolum, "labels", ad + ".txt")))
            kopyala(os.path.join(GORUNTU_KLASORU, bolum, "images", resim), satirlar, bolum, sayac)
            sayac[(bolum, "koli_eklenen")] += 1

    # Colab'a yüklemek için zip (klasör adı zip içinde "birlesik_tam/")
    with zipfile.ZipFile(ZIP_YOLU, "w", zipfile.ZIP_STORED) as z:   # jpg zaten sıkıştırılmış
        for kok, _, dosyalar in os.walk(CIKIS_KLASOR):
            for d in dosyalar:
                tam = os.path.join(kok, d)
                z.write(tam, os.path.relpath(tam, os.path.dirname(CIKIS_KLASOR)))

    print("bölüm  görüntü  (koli_eksik'ten)  koli  ezik  yirtik  islak   [sınıfı içeren görüntü sayısı]")
    for b in BOLUMLER:
        print(f"{b:6} {sayac[(b, 'goruntu')]:7}  {sayac[(b, 'koli_eklenen')]:15}  " +
              "  ".join(f"{sayac[(b, s)]:4}" for s in HEDEF_SINIFLAR))
    if eksik:
        print(f"\nUYARI: {len(eksik)} görüntü henüz onaylanmadı, veriye alınmadı: {eksik[:5]}")
    print(f"\nZip: {ZIP_YOLU} ({os.path.getsize(ZIP_YOLU) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
