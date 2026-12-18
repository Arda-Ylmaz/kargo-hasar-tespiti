"""
Koli önerisi kontrol aracı (yarı otomatik etiketlemenin "elle kontrol" adımı).

1. eğitimdeki modelin koli_eksik/ görüntüleri için önerdiği koli kutularını tek tek gösterir.
Öğrenci her görüntüde kutuları onaylar, yanlış olanları siler, kaçırılan kolileri çizer.
Onaylanan kutular YOLO biçiminde (güven sütunu olmadan) veri/koli_onaylari/ altına yazılır.

Kullanım:   python src/oneri_kontrol.py          (kaldığı yerden devam eder)
            python src/oneri_kontrol.py --ozet   (yalnızca kontrol özetini yazdırır)

Tuşlar:  Boşluk/Enter = onayla ve sonraki · Sol fare sürükle = yeni kutu çiz
         Sağ tık (kutu içinde) = kutuyu sil · Z = geri al · B = önceki görüntü · Q = çık

Teori: kavram_rehberi.md bölüm 7.8b
"""

import os
import sys
import glob

import cv2

from goruntu_kontrol import goruntu_oku

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GORUNTU_KLASORU = os.path.join(PROJE_KOKU, "veri", "birlesik", "koli_eksik")        # {bolum}/images/
ONERI_KLASORU = os.path.join(PROJE_KOKU, "veri", "sonuc_egitim1", "koli_onerileri")  # {bolum}/{ad}.txt
ONAY_KLASORU = os.path.join(PROJE_KOKU, "veri", "koli_onaylari")                     # çıktı: {bolum}/{ad}.txt
ELENMIS_KLASORU = os.path.join(PROJE_KOKU, "veri", "koli_onerileri_elenmis")         # oneri_on_eleme.py çıktısı
BOLUMLER = ["train", "valid", "test"]

KOLI_SINIF_NO = 0
YUKSEK_GUVEN_ESIGI = 0.7        # bu değerin altındaki öneriler turuncu çizilir (dikkat!)
MIN_KUTU_PIKSEL = 10            # bundan küçük sürüklemeler yanlış tıklama sayılır, kutu oluşmaz
MAKS_EKRAN_BOYU = 850           # görüntü ekrana sığsın diye uzun kenar en fazla bu kadar piksel
CIZGI_KALINLIGI = 2
SERIT_YUKSEKLIGI = 44          # üstteki 2 satırlık bilgi şeridinin yüksekliği (piksel)
AYNI_KUTU_IOU = 0.9             # özet: öneri ile onaylı kutu bu kadar örtüşüyorsa "değiştirilmeden kabul"

# Renkler (OpenCV BGR sırasıyla çalışır: Mavi, Yeşil, Kırmızı)
RENK_YUKSEK = (0, 200, 0)       # yeşil  : güveni yüksek öneri
RENK_DUSUK = (0, 140, 255)      # turuncu: güveni düşük öneri
RENK_ELLE = (255, 120, 0)       # mavi   : öğrencinin çizdiği kutu
RENK_YAZI = (255, 255, 255)

PENCERE_ADI = "Koli onerisi kontrolu"   # OpenCV pencere/yazılarında Türkçe karakter çıkmaz


# ----------------------------------------------------------------------------
# DOSYA OKUMA / YAZMA
# ----------------------------------------------------------------------------
def onerileri_oku(yol):
    # Ne yapar: "0 xc yc w h guven" satırlarını [xc, yc, w, h, guven] listesine çevirir.
    # Neden burada: Kutular 0-1 arası normalize koordinatta; ekrana çizerken piksele çevireceğiz.
    kutular = []
    if not os.path.exists(yol):
        return kutular
    with open(yol, encoding="utf-8") as f:
        for satir in f:
            parcalar = satir.split()
            if len(parcalar) < 5:
                continue
            xc, yc, w, h = map(float, parcalar[1:5])
            guven = float(parcalar[5]) if len(parcalar) > 5 else None   # None = elle çizilmiş
            kutular.append([xc, yc, w, h, guven])
    return kutular


def onaylari_yaz(yol, kutular):
    # Ne yapar: Onaylanan kutuları "0 xc yc w h" olarak yazar (güven sütunu atılır).
    # Neden: Eğitim etiketinde güven olmaz; artık bu kutular "doğru etiket" sayılır.
    #   Kutu yoksa boş dosya yazılır: "baktım, bu görüntüde koli yok" anlamına gelir.
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        for xc, yc, w, h, _ in kutular:
            f.write(f"{KOLI_SINIF_NO} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def gorev_listesi():
    # Ne yapar: Kontrol edilecek tüm görüntüleri (bölüm, ad, görüntü yolu) olarak toplar.
    # Neden şüpheliler önce: Önerisi boş ya da güveni düşük görüntüler dikkat ister; yorulmadan
    #   önce onlara bakmak daha az hata demek. Güveni yüksek olanlar çoğunlukla tek tuşla geçer.
    gorevler = []
    for bolum in BOLUMLER:
        for goruntu_yolu in sorted(glob.glob(os.path.join(GORUNTU_KLASORU, bolum, "images", "*"))):
            ad = os.path.splitext(os.path.basename(goruntu_yolu))[0]
            oneriler = onerileri_oku(os.path.join(ONERI_KLASORU, bolum, ad + ".txt"))
            en_dusuk_guven = min((k[4] for k in oneriler), default=0.0)   # öneri yoksa 0 → en başa
            gorevler.append((en_dusuk_guven, bolum, ad, goruntu_yolu))
    gorevler.sort()
    return [(bolum, ad, yol) for _, bolum, ad, yol in gorevler]


def onay_yolu(bolum, ad):
    return os.path.join(ONAY_KLASORU, bolum, ad + ".txt")


def kutulari_yukle(bolum, ad):
    # Ne yapar: Daha önce onaylandıysa onaylı kutuları, yoksa model önerilerini getirir.
    # Neden: "B" ile geri dönünce ya da ertesi gün devam edince senin kararın kaybolmasın.
    # Sıra: onaylı kutular > kurala göre elenmiş öneriler (oneri_on_eleme.py) > modelin ham önerileri
    if os.path.exists(onay_yolu(bolum, ad)):
        return onerileri_oku(onay_yolu(bolum, ad))
    elenmis = os.path.join(ELENMIS_KLASORU, bolum, ad + ".txt")
    if os.path.exists(elenmis):
        return onerileri_oku(elenmis)
    return onerileri_oku(os.path.join(ONERI_KLASORU, bolum, ad + ".txt"))


# ----------------------------------------------------------------------------
# KOORDİNAT DÖNÜŞÜMLERİ
# ----------------------------------------------------------------------------
def normalden_piksele(kutu, genislik, yukseklik):
    # Ne yapar: YOLO (merkez x, merkez y, genişlik, yükseklik; 0-1) → piksel köşeleri (x1, y1, x2, y2).
    # Neden: Görüntü bir matris; cv2.rectangle satır/sütun (piksel) indeksiyle çizer.
    xc, yc, w, h = kutu[:4]
    x1 = int((xc - w / 2) * genislik)
    y1 = int((yc - h / 2) * yukseklik)
    x2 = int((xc + w / 2) * genislik)
    y2 = int((yc + h / 2) * yukseklik)
    return x1, y1, x2, y2


def pikselden_normale(x1, y1, x2, y2, genislik, yukseklik):
    # Ne yapar: Fareyle çizilen piksel köşelerini YOLO biçimine çevirir (tersi işlem).
    # Neden min/max ve kırpma: Sağdan sola sürüklense ya da pencere dışına taşsa da kutu geçerli olsun.
    x1, x2 = sorted((max(0, min(x1, genislik)), max(0, min(x2, genislik))))
    y1, y2 = sorted((max(0, min(y1, yukseklik)), max(0, min(y2, yukseklik))))
    return [(x1 + x2) / 2 / genislik, (y1 + y2) / 2 / yukseklik,
            (x2 - x1) / genislik, (y2 - y1) / yukseklik, None]


def iou(a, b):
    # Ne yapar: İki normalize kutunun kesişim / birleşim oranı (0 = ayrık, 1 = aynı kutu).
    # Neden burada: Özette "model önerisi değiştirilmeden kabul edildi mi?" sorusunu yanıtlar.
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    kesisim = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    birlesim = a[2] * a[3] + b[2] * b[3] - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


# ----------------------------------------------------------------------------
# ÇİZİM
# ----------------------------------------------------------------------------
def ekran_olcegi(goruntu):
    # Ne yapar: Görüntüyü ekrana sığdırmak için küçültme oranı (büyütme yapmaz).
    yukseklik, genislik = goruntu.shape[:2]
    return min(1.0, MAKS_EKRAN_BOYU / max(genislik, yukseklik))


def kutu_rengi(kutu):
    guven = kutu[4]
    if guven is None:
        return RENK_ELLE
    return RENK_YUKSEK if guven >= YUKSEK_GUVEN_ESIGI else RENK_DUSUK


def ekrani_ciz(goruntu, kutular, bilgi, cizilen=None):
    # Ne yapar: Görüntünün kopyasına kutuları, güven değerlerini ve üst bilgi şeridini çizer.
    # Neden kopya: Orijinal matrisi bozmayalım; her fare hareketinde temiz görüntüden yeniden çizilir.
    ekran = goruntu.copy()
    yukseklik, genislik = ekran.shape[:2]
    for kutu in kutular:
        x1, y1, x2, y2 = normalden_piksele(kutu, genislik, yukseklik)
        renk = kutu_rengi(kutu)
        cv2.rectangle(ekran, (x1, y1), (x2, y2), renk, CIZGI_KALINLIGI)
        etiket = "elle" if kutu[4] is None else f"{kutu[4]:.2f}"
        cv2.putText(ekran, etiket, (x1 + 3, max(y1 - 5, SERIT_YUKSEKLIGI + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)
    if cizilen is not None:   # sürükleme sürerken geçici kutu
        cv2.rectangle(ekran, cizilen[0], cizilen[1], RENK_ELLE, 1)
    # Üst şerit: siyah dikdörtgen + beyaz yazı (okunabilirlik için)
    cv2.rectangle(ekran, (0, 0), (genislik, SERIT_YUKSEKLIGI), (0, 0, 0), -1)
    for satir_no, satir in enumerate(bilgi):
        cv2.putText(ekran, satir, (5, 17 + 20 * satir_no), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RENK_YAZI, 1)
    return ekran


# ----------------------------------------------------------------------------
# ETKİLEŞİM (fare)
# ----------------------------------------------------------------------------
class Durum:
    # Ne yapar: Fare fonksiyonu ile ana döngünün paylaştığı bilgiler (kutular, geri alma yığını...).
    def __init__(self):
        self.kutular = []
        self.gecmis = []          # geri alma için önceki kutu listeleri (yığın)
        self.baslangic = None     # sürüklemenin başladığı nokta
        self.anlik = None         # sürüklemenin şu anki noktası
        self.boyut = (1, 1)       # ekrandaki görüntü (genişlik, yükseklik)

    def kaydet(self):
        self.gecmis.append([k[:] for k in self.kutular])


def fare_olayi(olay, x, y, bayraklar, durum):
    # Ne yapar: Sol tuş sürükle → yeni kutu; sağ tık → tıklanan kutuyu sil.
    # Neden en küçük kutu silinir: İç içe kutularda içteki (genelde hedeflenen) silinsin.
    genislik, yukseklik = durum.boyut
    if olay == cv2.EVENT_LBUTTONDOWN:
        durum.baslangic = durum.anlik = (x, y)
    elif olay == cv2.EVENT_MOUSEMOVE and durum.baslangic is not None:
        durum.anlik = (x, y)
    elif olay == cv2.EVENT_LBUTTONUP and durum.baslangic is not None:
        x0, y0 = durum.baslangic
        durum.baslangic = durum.anlik = None
        if abs(x - x0) >= MIN_KUTU_PIKSEL and abs(y - y0) >= MIN_KUTU_PIKSEL:
            durum.kaydet()
            durum.kutular.append(pikselden_normale(x0, y0, x, y, genislik, yukseklik))
    elif olay == cv2.EVENT_RBUTTONDOWN:
        icindekiler = []
        for i, kutu in enumerate(durum.kutular):
            x1, y1, x2, y2 = normalden_piksele(kutu, genislik, yukseklik)
            if x1 <= x <= x2 and y1 <= y <= y2:
                icindekiler.append((kutu[2] * kutu[3], i))
        if icindekiler:
            durum.kaydet()
            durum.kutular.pop(min(icindekiler)[1])


# ----------------------------------------------------------------------------
# ÖZET
# ----------------------------------------------------------------------------
def kontrol_ozeti():
    # Ne yapar: Onaylanan görüntülerde model önerilerinin ne kadarının doğru çıktığını sayar.
    # Neden: Raporda "modelin önerilerinin %X'i değiştirilmeden kabul edildi" diyebilmek için;
    #   yarı otomatik etiketlemenin ne kadar emek kazandırdığının kanıtı.
    sayac = {"bakilan": 0, "toplam": 0, "kabul": 0, "silinen": 0, "eklenen": 0}
    for bolum, ad, _ in gorev_listesi():
        sayac["toplam"] += 1
        if not os.path.exists(onay_yolu(bolum, ad)):
            continue
        sayac["bakilan"] += 1
        oneriler = onerileri_oku(os.path.join(ONERI_KLASORU, bolum, ad + ".txt"))
        onaylar = onerileri_oku(onay_yolu(bolum, ad))
        eslesen_onaylar = set()
        for oneri in oneriler:
            adaylar = [(iou(oneri, o), j) for j, o in enumerate(onaylar) if j not in eslesen_onaylar]
            en_iyi = max(adaylar, default=(0.0, None))
            if en_iyi[0] >= AYNI_KUTU_IOU:
                sayac["kabul"] += 1
                eslesen_onaylar.add(en_iyi[1])
            else:
                sayac["silinen"] += 1      # silindi ya da belirgin biçimde değiştirildi
        sayac["eklenen"] += len(onaylar) - len(eslesen_onaylar)
    return sayac


def ozeti_yazdir():
    s = kontrol_ozeti()
    toplam_oneri = s["kabul"] + s["silinen"]
    oran = 100 * s["kabul"] / toplam_oneri if toplam_oneri else 0
    print(f"Kontrol edilen görüntü : {s['bakilan']}/{s['toplam']}")
    print(f"Değiştirilmeden kabul  : {s['kabul']}/{toplam_oneri} öneri (%{oran:.1f})")
    print(f"Silinen / düzeltilen   : {s['silinen']}")
    print(f"Elle eklenen kutu      : {s['eklenen']}")


# ----------------------------------------------------------------------------
# ANA DÖNGÜ
# ----------------------------------------------------------------------------
def main():
    gorevler = gorev_listesi()
    if not gorevler:
        print("Görüntü bulunamadı. veri/birlesik/koli_eksik/ ve veri/sonuc_egitim1/ klasörlerini kontrol et.")
        return

    # Kaldığı yerden devam: onaylanmamış ilk görüntüden başla
    sira = next((i for i, (b, a, _) in enumerate(gorevler) if not os.path.exists(onay_yolu(b, a))), None)
    if sira is None:
        print("Tüm görüntüler zaten kontrol edilmiş.")
        ozeti_yazdir()
        return

    durum = Durum()
    cv2.namedWindow(PENCERE_ADI, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(PENCERE_ADI, fare_olayi, durum)
    yuklu_sira = None
    goruntu = None

    while 0 <= sira < len(gorevler):
        bolum, ad, goruntu_yolu = gorevler[sira]

        # Yeni görüntüye geçildiyse: oku, ekrana sığdır, kutuları yükle
        if yuklu_sira != sira:
            ham = goruntu_oku(goruntu_yolu)
            if ham is None:
                print("Okunamadı, atlanıyor:", goruntu_yolu)
                sira += 1
                continue
            olcek = ekran_olcegi(ham)
            goruntu = cv2.resize(ham, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
            durum.boyut = (goruntu.shape[1], goruntu.shape[0])
            durum.kutular = kutulari_yukle(bolum, ad)
            durum.gecmis = []
            yuklu_sira = sira

        bitti = sum(os.path.exists(onay_yolu(b, a)) for b, a, _ in gorevler)
        bilgi = [f"[#{sira + 1}] {bolum}   kalan: {len(gorevler) - bitti}   kutu: {len(durum.kutular)}",
                 "Bosluk=onayla  surukle=ciz  sag tik=sil  Z=geri al  B=onceki  Q=cik"]
        cizilen = (durum.baslangic, durum.anlik) if durum.baslangic else None
        cv2.imshow(PENCERE_ADI, ekrani_ciz(goruntu, durum.kutular, bilgi, cizilen))

        tus = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(PENCERE_ADI, cv2.WND_PROP_VISIBLE) < 1:   # pencere X ile kapatıldı
            break
        if tus in (32, 13):                      # Boşluk / Enter → onayla
            onaylari_yaz(onay_yolu(bolum, ad), durum.kutular)
            # Sonraki ONAYLANMAMIŞ görüntüye atla (ön kontrolde onaylananları tekrar gösterme)
            sira = next((i for i in range(sira + 1, len(gorevler))
                         if not os.path.exists(onay_yolu(*gorevler[i][:2]))), len(gorevler))
        elif tus in (ord("z"), ord("Z")) and durum.gecmis:
            durum.kutular = durum.gecmis.pop()
        elif tus in (ord("b"), ord("B")) and sira > 0:
            sira -= 1
        elif tus in (ord("q"), ord("Q"), 27):    # Q / Esc → çık (onaylananlar zaten kayıtlı)
            break

    cv2.destroyAllWindows()
    ozeti_yazdir()


if __name__ == "__main__":
    if "--ozet" in sys.argv:
        ozeti_yazdir()
    else:
        main()
