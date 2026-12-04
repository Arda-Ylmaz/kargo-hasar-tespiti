"""
OpenCV ile görüntü kalite kontrolleri (veri temizliği için).

  - goruntu_oku       : Türkçe karakterli yollarda da çalışan görüntü okuma
  - yapay_blok_var_mi : veri artırmayla yapıştırılmış düz siyah dikdörtgeni (cutout) bulur
  - fark_karmasi      : görüntünün 64 bitlik parmak izini (dHash) çıkarır
  - hamming_uzakligi  : iki parmak izi arasındaki farklı bit sayısı
  - benzer_gruplar    : parmak izi birbirine yakın görüntüleri zincirleme gruplar

Teori: kavram_rehberi.md bölüm 7.7b
"""

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
# Yapay blok tespiti
YEREL_PENCERE = 7               # standart sapmanın hesaplandığı komşuluk (7x7)
DUZLUK_STD_ESIGI = 1.5          # bu değerin altındaki yerel std = "düz" piksel
MIN_BLOK_ALAN_ORANI = 0.003     # blok en az görüntünün %0,3'ü kadar olmalı
MIN_BLOK_KENAR_ORANI = 0.05     # bloğun kısa kenarı en az görüntü boyutunun %5'i (ince şeritleri ele)
DIKDORTGENLIK_ESIGI = 0.90      # bileşen alanı / çevreleyen kutu alanı
SIYAH_ESIGI = 25                # bloğun ortalama gri değeri bunun altındaysa "siyah"
KENAR_PAYI = 2                  # görüntü kenarına bu kadar yakın bloklar dolgu sayılır, elenmez

# Parmak izi (dHash)
KARMA_GENISLIK = 9              # 9 sütun -> her satırda 8 komşu karşılaştırması
KARMA_YUKSEKLIK = 8             # 8 satır -> 8 x 8 = 64 bit


# ----------------------------------------------------------------------------
# OKUMA
# ----------------------------------------------------------------------------
def goruntu_oku(yol):
    # Ne yapar: Görüntüyü BGR matris olarak okur; okunamazsa None döner.
    # Neden cv2.imread değil: Windows'ta cv2.imread Türkçe karakterli yolları ("Görüntü Proje")
    #   açamıyor. Dosyayı önce NumPy ile bayt dizisi olarak okuyup cv2.imdecode ile çözüyoruz.
    try:
        baytlar = np.fromfile(yol, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(baytlar, cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------
# YAPAY BLOK
# ----------------------------------------------------------------------------
def yerel_standart_sapma(gri, pencere=YEREL_PENCERE):
    # Ne yapar: Her pikselin pencere x pencere komşuluğundaki standart sapmayı hesaplar.
    # Neden böyle: Var = E[x²] − (E[x])². E[...] = ortalama filtresi (cv2.blur), yani
    #              iki filtreyle tüm görüntünün yerel varyansı tek seferde bulunur.
    g = gri.astype(np.float32)
    ortalama = cv2.blur(g, (pencere, pencere))
    kare_ortalama = cv2.blur(g * g, (pencere, pencere))
    varyans = np.maximum(kare_ortalama - ortalama * ortalama, 0)   # yuvarlama hatası eksiye düşürmesin
    return np.sqrt(varyans)


def yapay_blok_var_mi(gri):
    # Ne yapar: Görüntüde kenara değmeyen, düz, dikdörtgen, siyah bir blok varsa True döner.
    # Neden burada: Bu bloklar hasarın üstünü kapatıp modele yanlış bilgi verir.
    h, w = gri.shape
    duz_maske = (yerel_standart_sapma(gri) < DUZLUK_STD_ESIGI).astype(np.uint8)

    # Bağlı bileşenler: maskede birbirine değen düz piksel kümeleri ve her birinin kutusu/alanı
    adet, etiketler, istatistik, _ = cv2.connectedComponentsWithStats(duz_maske, connectivity=8)
    for i in range(1, adet):                         # 0 = düz olmayan pikseller (arka plan)
        x, y, bw, bh, alan = istatistik[i]
        if alan < MIN_BLOK_ALAN_ORANI * h * w:
            continue
        if min(bw / w, bh / h) < MIN_BLOK_KENAR_ORANI:
            continue
        if alan / (bw * bh) < DIKDORTGENLIK_ESIGI:
            continue
        kenara_degiyor = (x <= KENAR_PAYI or y <= KENAR_PAYI or
                          x + bw >= w - KENAR_PAYI or y + bh >= h - KENAR_PAYI)
        if kenara_degiyor:
            continue
        if gri[etiketler == i].mean() < SIYAH_ESIGI:
            return True
    return False


# ----------------------------------------------------------------------------
# PARMAK İZİ VE GRUPLAMA
# ----------------------------------------------------------------------------
def fark_karmasi(gri):
    # Ne yapar: Görüntüyü 9x8'e küçültüp her satırda komşu pikselleri karşılaştırır -> 64 bit.
    # Neden: Küçültme ayrıntıyı/gürültüyü atar, genel parlaklık yapısı kalır. Kırpma, sıkıştırma
    #        veya hafif gürültü parmak izini çok az değiştirir.
    kucuk = cv2.resize(gri, (KARMA_GENISLIK, KARMA_YUKSEKLIK), interpolation=cv2.INTER_AREA)
    return (kucuk[:, 1:] > kucuk[:, :-1]).flatten()      # sağdaki komşu daha parlak mı?


def hamming_uzakligi(karma1, karma2):
    # Kaç bit farklı? 0 = aynı yapı, ilgisiz iki görüntüde ortalama ~32
    return int(np.count_nonzero(karma1 != karma2))


def benzer_gruplar(karmalar, esik):
    # Ne yapar: Uzaklığı <= esik olan görüntüleri zincirleme aynı gruba koyar.
    #           (A~B ve B~C ise A, B, C aynı gruptur — video kareleri böyle zincirlenir.)
    # Döndürür: her görüntü için bir grup numarası listesi.
    n = len(karmalar)
    ebeveyn = list(range(n))       # her eleman başta kendi grubunun temsilcisi

    def temsilci(i):
        while ebeveyn[i] != i:
            ebeveyn[i] = ebeveyn[ebeveyn[i]]   # yolu kısalt (sonraki aramalar hızlı olsun)
            i = ebeveyn[i]
        return i

    matris = np.array(karmalar)
    for i in range(n):
        # i'nin kendisinden sonraki tüm görüntülerle uzaklığı (tek seferde, NumPy ile)
        uzakliklar = np.count_nonzero(matris[i + 1:] != matris[i], axis=1)
        for j in np.nonzero(uzakliklar <= esik)[0]:
            ebeveyn[temsilci(i + 1 + j)] = temsilci(i)

    return [temsilci(i) for i in range(n)]
