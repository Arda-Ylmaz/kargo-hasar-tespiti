"""
Uçtan uca tahmin akışı: fotoğraf -> YOLO (koli + hasar kutuları) -> H3 şiddet hesabı -> derece.

H3 (hasar_siddet.py) ETİKET kutularıyla doğrulandı (%77). Gerçek kullanımda kutular modelden gelir;
bu dosya ikisini birleştirir. Şiddet hesabı yeniden yazılmadı, hasar_siddet.py'den import edilir.

Eğitim yapmadan, yalnızca kurallarla yapılan iyileştirmeler (hepsi VALID kümesinde ayarlandı):
  a) sınıfa özel güven eşiği   b) hasarı içeren koliyi seçme + yedek koli   c) hasar kutusunu küçültme

Kullanım:
  python src/tahmin_akisi.py --resim test_gorselleri/ornek.jpg   # tek fotoğraf
  python src/tahmin_akisi.py --ayar-tara                          # iyileştirmeleri VALID'de dene
  python src/tahmin_akisi.py --degerlendir --bolum test           # seçilen ayarla ölç (test bir kez)

Teori: kavram_rehberi.md bölüm 9b–9c
"""

import argparse
import csv
import os
from collections import Counter

import cv2

import hasar_siddet
from goruntu_kontrol import goruntu_oku
from hasar_siddet import (KOLI_SINIF_NO, SINIF_ADLARI, alan, cokgen_maskesi, degerlendirilecekler, derece,
                          gercek_oran, goruntu_yaz, hasarlari_kolilere_ata, kesisim, koli_hasar_orani,
                          kutu_ara_adimlari, kutulari_oku, parlaklik_kanali, saglam_referans)

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Ne yapar: Kullanılan YOLO ağırlıkları (model değişimi yalnızca bu satırla yapılır).
# Neden 3a: VALID'de seçildi (sonuclar/egitim3/valid_secim.csv). 2b ile farklar gürültü düzeyinde
#   (mAP 0,501 / 0,490; uçtan uca %64,5 / %63,1 = 2 koli); 3a temiz etiketle eğitildi, 2b sahte koli etiketleriyle.
MODEL_YOLU = os.path.join(PROJE_KOKU, "veri", "sonuc_egitim3", "egitimler", "egitim3a_v8s_temiz", "weights", "best.pt")
CIKTI_KLASORU = os.path.join(PROJE_KOKU, "sonuclar", "uctan_uca")

# Ne yapar: YOLO bu güvenin altını hiç döndürmez; sınıf eşikleri sonra kuralla uygulanır.
# Neden bu değer: Denenen en düşük sınıf eşiğinin (0,10) altında olmalı ki model bir kez çalışıp tüm ayarlar denenebilsin.
YOLO_ALT_CONF = 0.05

# Ne yapar: Koli kutusu için güven eşiği.
# Neden bu değer: Ultralytics varsayılanı; koli AP ≈0,90 olduğu için ayara gerek görülmedi (ayar hasar sınıflarında).
CONF_KOLI = 0.25

# Ne yapar: Hasar sınıflarına özel güven eşikleri (iyileştirme a).
# Neden bu değer (valid): 0,20 / 0,15 / 0,10 denendi; kaçırılan hasar 21 -> 17'ye indi ama sahte kutular
#   oran sapmasını 32 -> 40'a çıkardı. Uyum hiçbirinde tabanı (%45,2) geçmedi -> 0,25'te bırakıldı.
CONF_HASAR = {"ezik": 0.25, "yirtik": 0.25, "islak": 0.25}

# Ne yapar: Güveni bu eşik ile CONF_HASAR arasında kalan hasar kutuları "olası hasar" sayılır:
#   kesikli turuncu çizilir, tabloda "olası (elle kontrol)" yazar, DERECE HESABINA KATILMAZ.
# Neden: Model hasarı zayıf güvenle görüp eşikte eleyebiliyor; "hasar tespit edilmedi" koli sağlam demek değil.
# Neden 0,10 (VALID, --olasi-tara; 27 hasarsız koli, hasarı tamamen kaçırılan 12 koli):
#   0,05: yanlış uyarı %18,5, yakalanan kaçırma %83,3 · 0,10: %11,1 / %66,7 · 0,15: %3,7 / %25,0.
#   0,05 iki kaçırma için iki yanlış uyarı daha ekliyor; 0,15 yakalamayı çökertiyor -> 0,10. None = kapalı.
OLASI_HASAR_ESIGI = 0.10

# Ne yapar: Olası kutu, kesin bir hasar kutusuyla en az bu IoU'da çakışıyorsa gösterilmez (aynı bölge zaten raporlandı).
OLASI_CAKISMA_IOU = 0.5

# Ne yapar: NMS'te aynı sınıftan iki kutu bu IoU'yu aşarsa zayıf olan silinir.
# Neden bu değer: Ultralytics varsayılanı; değiştirilmedi.
NMS_IOU_ESIGI = 0.7

# Ne yapar: Modelin giriş boyutu. Neden: eğitimdeki boyutla aynı olmalı.
GORUNTU_BOYUTU = 640

# Ne yapar: Tek fotoğraf modunda birden çok koli varsa hangisinin raporlanacağı (iyileştirme b).
# "hasar_iceren": hasar kutularıyla en çok kesişen koli; "en_guvenli": en yüksek güvenli koli.
# Neden bu değer: Değerlendirme her etiket koliyi ayrı eşleştirdiği için valid uyumunu değiştirmez;
#   tek fotoğrafta kullanıcıya arka plandaki sağlam koli yerine hasarlı koliyi gösterir.
KOLI_SECIMI = "hasar_iceren"

# Ne yapar: Hiç koliye değmeyen hasar kutuları varsa, onları kapsayan kutu her yönde bu oran kadar
#   büyütülüp "yedek koli" kabul edilir (iyileştirme b). None = kapalı.
# Neden bu değer (valid): 0 / 0,25 / 0,5 / 1,0 denendi, hiçbiri uyumu değiştirmedi (%45,2): valid'de koliye
#   değmeyen hasar kutusu yok. Etkisiz kural eklenmez -> kapalı.
YEDEK_KOLI_GENISLETME = None

# Ne yapar: Hasar kutusu maskeden önce her kenardan bu oran kadar içeri çekilir (iyileştirme c). 0 = kapalı.
#   V_ref yine ORİJİNAL kutunun dışından alınır (kenardaki hasar referansı bozmasın).
# Neden bu değer (valid): 0,05 / 0,10 / 0,15 / 0,20 denendi -> %47,9 / %47,3 / %43,6 / %38,8 (taban %45,2).
#   Fazla küçültme gerçek hasarı da kesiyor; en iyi 0,05.
KUTU_KUCULTME = 0.05

# Ne yapar: Değerlendirmede tahmin koli ile etiket koli "aynı koli" sayılsın diye gereken IoU.
# Neden bu değer: mAP@0,5 ile aynı ölçüt.
ESLESME_IOU_ESIGI = 0.5

ORNEK_SAYISI = 6                # 3 doğru + 3 hatalı örnek görsel

# Çizim renkleri (BGR)
RENK_KOLI = (255, 160, 0)
RENK_YEDEK_KOLI = (128, 128, 128)
RENK_HASAR = {"ezik": (0, 165, 255), "yirtik": (0, 0, 255), "islak": (255, 0, 160)}
RENK_OLASI = (0, 140, 255)      # turuncu: olası hasar (kesikli)
KESIK_UZUNLUGU = 12             # kesikli çizgide dolu parça uzunluğu (piksel)


def varsayilan_ayar():
    # Ne yapar: Dosya başındaki sabitleri tek sözlükte toplar; ayar taramasında bu sözlük değiştirilir.
    return {"conf_koli": CONF_KOLI, "conf_hasar": dict(CONF_HASAR), "koli_secimi": KOLI_SECIMI,
            "yedek_genisletme": YEDEK_KOLI_GENISLETME, "kucultme": KUTU_KUCULTME,
            "olasi_esik": OLASI_HASAR_ESIGI}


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
    # Ne yapar: Görüntüdeki tüm kutuları (sınıf, güven, x1, y1, x2, y2) olarak döner; NMS model içinde yapılır.
    # Neden düşük conf: Sınıfa özel eşik sonradan uygulanacak; burada hiçbir aday kaybolmasın.
    sonuc = model.predict(goruntu, conf=YOLO_ALT_CONF, iou=NMS_IOU_ESIGI, imgsz=GORUNTU_BOYUTU, verbose=False)[0]
    h, w = goruntu.shape[:2]
    kutular = []
    for sinif, guven, xyxy in zip(sonuc.boxes.cls.tolist(), sonuc.boxes.conf.tolist(), sonuc.boxes.xyxy.tolist()):
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
        kutular.append((int(sinif), float(guven), max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)))
    return kutular


def guvene_gore_filtrele(tahminler, ayar):
    # Ne yapar: Her kutuyu kendi sınıfının eşiğiyle süzer (iyileştirme a).
    # Neden sınıfa özel: Model yırtığa koliden çok daha az emin; tek eşik ya yırtığı kaçırır ya koliye sahte kutu ekler.
    kalan = []
    for t in tahminler:
        esik = ayar["conf_koli"] if t[0] == KOLI_SINIF_NO else ayar["conf_hasar"][SINIF_ADLARI[t[0]]]
        if t[1] >= esik:
            kalan.append(t)
    return kalan


def olasi_hasarlar(tahminler, ayar):
    # Ne yapar: Güveni [olasi_esik, sınıf eşiği) aralığındaki hasar kutularını ayırır.
    # Neden ayrı liste: Bu kutular dereceyi DEĞİŞTİRMEZ; yalnızca kullanıcıya "elle kontrol et" uyarısı içindir.
    if ayar.get("olasi_esik") is None:
        return []
    return [t for t in tahminler if t[0] != KOLI_SINIF_NO
            and ayar["olasi_esik"] <= t[1] < ayar["conf_hasar"][SINIF_ADLARI[t[0]]]]


def iou(a, b):
    # Ne yapar: İki kutunun kesişim / birleşim oranı (0 = hiç değmiyor, 1 = tam üst üste).
    k = kesisim(a, b)
    if k is None:
        return 0.0
    return alan(k) / (alan(a) + alan(b) - alan(k))


# ----------------------------------------------------------------------------
# KURAL TABANLI İYİLEŞTİRMELER (b, c)
# ----------------------------------------------------------------------------
def yedek_koli_ekle(tahminler, genislik, yukseklik, genisletme):
    # Ne yapar: Hiçbir koliye değmeyen hasar kutularını kapsayan kutuyu büyütüp güveni 0 olan "yedek koli" ekler.
    # Neden: Koli kaçırıldığında hasar bilgisi tamamen kayboluyordu; hasar varsa etrafı büyük olasılıkla kolidir.
    if genisletme is None:
        return tahminler
    koliler = [t[2:] for t in tahminler if t[0] == KOLI_SINIF_NO]
    yetim = [t[2:] for t in tahminler if t[0] != KOLI_SINIF_NO
             and all(kesisim(t[2:], k) is None for k in koliler)]
    if not yetim:
        return tahminler
    x1, y1 = min(k[0] for k in yetim), min(k[1] for k in yetim)
    x2, y2 = max(k[2] for k in yetim), max(k[3] for k in yetim)
    dx, dy = int(genisletme * (x2 - x1)), int(genisletme * (y2 - y1))
    yedek = (KOLI_SINIF_NO, 0.0, max(x1 - dx, 0), max(y1 - dy, 0), min(x2 + dx, genislik), min(y2 + dy, yukseklik))
    return tahminler + [yedek]


def kutu_kucult(kutu, oran):
    # Ne yapar: Kutuyu her kenardan genişliğinin/yüksekliğinin `oran` katı kadar içeri çeker (iyileştirme c).
    # Neden: YOLO hasar kutusunu büyük çiziyor; kenar şeridine sağlam karton, gölge ve arka plan giriyor.
    x1, y1, x2, y2 = kutu
    dx, dy = int(oran * (x2 - x1)), int(oran * (y2 - y1))
    if x2 - x1 - 2 * dx < 2 or y2 - y1 - 2 * dy < 2:
        return kutu                               # çok küçük kutu küçültülmez
    return (x1 + dx, y1 + dy, x2 - dx, y2 - dy)


# ----------------------------------------------------------------------------
# KOLİ BAŞINA ŞİDDET
# ----------------------------------------------------------------------------
def kolileri_degerlendir(goruntu, ham_tahminler, ayar):
    # Ne yapar: Ham YOLO kutularından her koli için hasarları, oranı ve dereceyi hesaplar.
    # Neden hasar_siddet fonksiyonları: Etiketle doğrulanan yöntemin AYNISI çalışsın; fark yalnızca kutulardan gelsin.
    h, w = goruntu.shape[:2]
    tahminler = guvene_gore_filtrele(ham_tahminler, ayar)
    tahminler = yedek_koli_ekle(tahminler, w, h, ayar["yedek_genisletme"])
    koliler = [t for t in tahminler if t[0] == KOLI_SINIF_NO]
    hasarlar = [t for t in tahminler if t[0] != KOLI_SINIF_NO]

    # hasar_siddet.hasarlari_kolilere_ata (sınıf, x1, y1, x2, y2) bekler -> güveni ayırıp veriyoruz
    koli_kutulari, atama = hasarlari_kolilere_ata([(t[0], *t[2:]) for t in koliler + hasarlar])
    v = parlaklik_kanali(goruntu)
    sonuclar = []
    for i, koli in enumerate(koli_kutulari):
        kaynak_koli = koliler[i]
        kayit = {"koli": tuple(koli), "koli_guven": kaynak_koli[1], "yedek": kaynak_koli[1] == 0.0,
                 "hasarlar": [], "olasi": [], "oran": 0.0, "derece": "hasarsiz"}
        for sinif, *kutu in atama[i]:
            # atama koli dışına taşan kısmı keser; güveni en çok örtüşen orijinal kutudan alırız
            kaynak = max(hasarlar, key=lambda t: iou(tuple(kutu), tuple(t[2:])) if t[0] == sinif else -1)
            kayit["hasarlar"].append({"tur": SINIF_ADLARI[sinif], "guven": kaynak[1], "kutu": tuple(kutu)})
        if atama[i] and alan(koli) > 0:
            v_ref = saglam_referans(v, koli, atama[i])               # referans: ORİJİNAL kutuların dışı
            kucuk = [(s, *kutu_kucult(tuple(k), ayar["kucultme"])) for s, *k in atama[i]]
            oran, maske, _, ara = koli_hasar_orani(v, koli, kucuk, v_ref=v_ref)
            kayit.update(oran=oran, derece=derece(oran), maske=maske, v_ref=v_ref)
            # Kutu başına oran: o kutunun temiz maskesi / koli alanı (tabloda gösterilir).
            # Not: kutular çakışırsa toplamları kolinin oranını aşabilir; koli oranı birleşik maskeden gelir.
            for hasar, (_, *hesap_kutusu), a in zip(kayit["hasarlar"], kucuk, ara):
                hasar_orani = 100.0 * a["temiz"].sum() / alan(koli)
                hasar.update(oran=hasar_orani, derece=derece(hasar_orani), hesap_kutusu=tuple(hesap_kutusu))
        sonuclar.append(kayit)
    olasilari_kolilere_ekle(sonuclar, olasi_hasarlar(ham_tahminler, ayar))
    return sonuclar


def olasilari_kolilere_ekle(sonuclar, olasilar):
    # Ne yapar: Her olası hasar kutusunu en çok kesiştiği koliye ekler (hiçbir koliye değmeyen atılır).
    # Neden oran/derece hesaplandıktan SONRA: derece yalnızca kesin (eşiği geçen) kutulardan gelsin.
    for sinif, guven, *kutu in olasilar:
        kutu = tuple(kutu)
        en_iyi, en_iyi_alan = None, 0
        for kayit in sonuclar:
            k = kesisim(kayit["koli"], kutu)
            if k is not None and alan(k) > en_iyi_alan:
                en_iyi, en_iyi_alan = kayit, alan(k)
        if en_iyi is None:
            continue
        # Aynı yeri zaten kesin bir hasar kutusu gösteriyorsa tekrar uyarma
        if any(iou(kutu, h["kutu"]) >= OLASI_CAKISMA_IOU for h in en_iyi["hasarlar"]):
            continue
        en_iyi["olasi"].append({"tur": SINIF_ADLARI[sinif], "guven": guven, "kutu": kesisim(en_iyi["koli"], kutu)})


def hasar_kesisimi(kayit):
    # Ne yapar: Kolinin içindeki hasar kutularının toplam alanı (koli seçimi için).
    return sum(alan(h["kutu"]) for h in kayit["hasarlar"])


def koli_sec(sonuclar, mod):
    # Ne yapar: Tek fotoğraf modunda raporlanacak koliyi seçer (iyileştirme b).
    # Neden "hasar_iceren": Arka planda daha net görünen sağlam bir koli en güvenli olabilir;
    #   kullanıcı hasarlı koliyi görmek ister.
    if not sonuclar:
        return []
    if mod == "hasar_iceren":
        # olası hasar yalnızca eşitlikte (hiçbir kolide kesin hasar yokken) belirleyici olur
        return [max(sonuclar, key=lambda s: (hasar_kesisimi(s), len(s["olasi"]), s["koli_guven"]))]
    return [max(sonuclar, key=lambda s: s["koli_guven"])]


def mesaj(sonuclar):
    # Ne yapar: Kullanıcıya anlaşılır özet cümlesi üretir (koli yok / hasar yok / derece).
    if not sonuclar:
        return f"Fotoğrafta koli ya da hasar bulunamadı (koli güven eşiği {CONF_KOLI:.2f}). Koliyi kadraja tam alıp yeniden çekin."
    s = sonuclar[0]
    uyari = "  ⚠ Olası hasar var, elle kontrol edin." if s["olasi"] else ""
    if not s["hasarlar"]:
        return f"Koli bulundu (güven {s['koli_guven']:.2f}) ama hasar tespit edilmedi.{uyari}"
    turler = ", ".join(sorted({h["tur"] for h in s["hasarlar"]}))
    kaynak = "yedek koli (hasar çevresi)" if s["yedek"] else f"koli (güven {s['koli_guven']:.2f})"
    return f"{kaynak}: {turler} — hasar oranı %{s['oran']:.1f} -> {s['derece'].upper()}{uyari}"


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


def kesikli_dikdortgen(goruntu, kutu, renk, kalinlik):
    # Ne yapar: OpenCV'de hazır kesikli çizgi yok; kenarları KESIK_UZUNLUGU'luk parçalarla, arada boşluk bırakarak çizer.
    x1, y1, x2, y2 = kutu
    adim = 2 * KESIK_UZUNLUGU
    for x in range(x1, x2, adim):
        son = min(x + KESIK_UZUNLUGU, x2)
        cv2.line(goruntu, (x, y1), (son, y1), renk, kalinlik)
        cv2.line(goruntu, (x, y2), (son, y2), renk, kalinlik)
    for y in range(y1, y2, adim):
        son = min(y + KESIK_UZUNLUGU, y2)
        cv2.line(goruntu, (x1, y), (x1, son), renk, kalinlik)
        cv2.line(goruntu, (x2, y), (x2, son), renk, kalinlik)


def derece_yazisi(kayit):
    # Ne yapar: Kutu etiketindeki derece yazısı. "hasarsiz" yerine "HASAR TESPİT EDİLMEDİ" (Hershey fontu
    #   Türkçe karakter çizemediği için görüntüde ASCII yazılır): model bulamadı ≠ koli kesin sağlam.
    return "HASAR TESPIT EDILMEDI" if kayit["derece"] == "hasarsiz" else kayit["derece"].upper()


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
        for h in s.get("olasi", []):
            kesikli_dikdortgen(cizim, h["kutu"], RENK_OLASI, kalinlik)
            yazi_kutusu(cizim, f"olasi {h['tur']} {h['guven']:.2f}", h["kutu"][0], h["kutu"][1], RENK_OLASI)
        renk = RENK_YEDEK_KOLI if s["yedek"] else RENK_KOLI
        cv2.rectangle(cizim, (x1, y1), (x2, y2), renk, kalinlik)
        bas = "yedek koli" if s["yedek"] else f"koli {s['koli_guven']:.2f}"
        yazi_kutusu(cizim, f"{bas} | %{s['oran']:.1f} {derece_yazisi(s)}", x1,
                    y2 if y2 < goruntu.shape[0] - 10 else y2 - 10, renk)
    return cizim


# ----------------------------------------------------------------------------
# TEK FOTOĞRAF
# ----------------------------------------------------------------------------
def tahmin_et(resim_yolu, model=None, ayar=None):
    # Ne yapar: Tek fotoğrafta uçtan uca akış. Dönüş: (sonuç listesi, mesaj, çizilmiş görüntü).
    # Sonuç listesi: tür, güven, kutu, oran, derece (maske dışarıda bırakılır).
    ayar = ayar or varsayilan_ayar()
    goruntu = goruntu_oku(resim_yolu)
    if goruntu is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {resim_yolu}")
    model = model or model_yukle()
    sonuclar = koli_sec(kolileri_degerlendir(goruntu, yolo_tahmin(model, goruntu), ayar), ayar["koli_secimi"])
    disari = [{k: v for k, v in s.items() if k != "maske"} for s in sonuclar]
    return disari, mesaj(sonuclar), ciz(goruntu, sonuclar)


def ara_adimlar(resim_yolu, kayit, hasar_no):
    # Ne yapar: tahmin_et'in döndürdüğü bir kolinin `hasar_no`'ncu hasar kutusu için ara görüntüleri verir.
    # Neden: Arayüz hesap yapmasın; şiddet hesabında kullanılan AYNI kutu (küçültülmüş) ve AYNI V_ref kullanılır.
    goruntu = goruntu_oku(resim_yolu)
    hasar = kayit["hasarlar"][hasar_no]
    adimlar = kutu_ara_adimlari(goruntu, hasar["hesap_kutusu"], kayit["v_ref"])
    adimlar["tur"] = hasar["tur"]
    return adimlar


# ----------------------------------------------------------------------------
# DEĞERLENDİRME
# ----------------------------------------------------------------------------
def tahminleri_onbellekle(bolum, model):
    # Ne yapar: Bölümdeki her görüntü için YOLO'yu BİR KEZ çalıştırıp ham kutuları saklar.
    # Neden: Ayar taramasında eşik/kural değişir ama model çıktısı değişmez; tekrar çalıştırmak gereksiz.
    onbellek = []
    for ad, resim, etiket, cokgen in degerlendirilecekler(bolum):
        goruntu = goruntu_oku(resim)
        onbellek.append({"ad": ad, "resim": resim, "etiket": etiket, "cokgen": cokgen,
                         "tahmin": yolo_tahmin(model, goruntu)})
    return onbellek


def hata_nedeni(etiket_turler, tahmin, sistem_derece, gercek_derece):
    # Ne yapar: Yanlış derecenin nedenini adlandırır (raporda sayılabilsin diye).
    if tahmin is None:
        return "koli kaçırıldı"
    if not tahmin["hasarlar"]:
        return "hasar kaçırıldı"
    if sistem_derece == gercek_derece:
        return ""
    if not ({h["tur"] for h in tahmin["hasarlar"]} & etiket_turler):
        return "yanlış tür"
    return "oran sapması"


def degerlendir(onbellek, ayar, ornek_topla=False):
    # Ne yapar: Her hasarlı ETİKET kolisini, IoU ≥ 0,5 ile eşleşen tahmin kolisiyle karşılaştırır.
    # Gerçek derece: çokgen + etiket koli kutusu (H3 ile aynı ölçüt). Sistem derecesi: tamamen tahmin kutularından.
    satirlar, adaylar = [], []
    for kayit in onbellek:
        goruntu = goruntu_oku(kayit["resim"])
        h, w = goruntu.shape[:2]
        etiket_koliler, etiket_atama = hasarlari_kolilere_ata(kutulari_oku(kayit["etiket"], w, h))
        maske = cokgen_maskesi(kayit["cokgen"], w, h)
        tahminler = kolileri_degerlendir(goruntu, kayit["tahmin"], ayar)
        for i, koli in enumerate(etiket_koliler):
            if not etiket_atama[i] or alan(koli) == 0:
                continue                                    # H3'teki gibi yalnızca hasarlı koliler
            gercek = gercek_oran(maske, koli)
            en_iyi = max(tahminler, key=lambda t: iou(koli, t["koli"]), default=None)
            if en_iyi is not None and iou(koli, en_iyi["koli"]) < ESLESME_IOU_ESIGI:
                en_iyi = None
            sistem = en_iyi["derece"] if en_iyi else "bulunamadi"
            etiket_turler = {SINIF_ADLARI[a[0]] for a in etiket_atama[i]}
            satirlar.append({
                "ad": kayit["ad"], "etiket_turler": "+".join(sorted(etiket_turler)),
                "tahmin_turler": "+".join(sorted({x["tur"] for x in en_iyi["hasarlar"]})) if en_iyi else "",
                "yedek_koli": int(en_iyi["yedek"]) if en_iyi else "",
                "koli_alan_orani": f"{alan(koli) / (w * h):.3f}",
                "koli_iou": f"{iou(koli, en_iyi['koli']):.2f}" if en_iyi else "",
                "oran": f"{en_iyi['oran']:.2f}" if en_iyi else "", "gercek": f"{gercek:.2f}",
                "sistem_derece": sistem, "gercek_derece": derece(gercek),
                "hata_nedeni": hata_nedeni(etiket_turler, en_iyi, sistem, derece(gercek)),
            })
            if ornek_topla:
                adaylar.append((satirlar[-1], goruntu, tahminler))
    return satirlar, adaylar


def uyum(satirlar):
    return 100.0 * sum(s["sistem_derece"] == s["gercek_derece"] for s in satirlar) / len(satirlar)


def ozet(satirlar):
    # Ne yapar: Uyum yüzdesi ve hata nedeni sayıları (tablolar için tek satır).
    say = Counter(s["hata_nedeni"] for s in satirlar)
    return (f"%{uyum(satirlar):5.1f}  hasar kaçırıldı {say['hasar kaçırıldı']:2}  koli kaçırıldı {say['koli kaçırıldı']:2}"
            f"  oran sapması {say['oran sapması']:2}  yanlış tür {say['yanlış tür']:2}")


def ayar_tara(onbellek):
    # Ne yapar: Her iyileştirmeyi TEK BAŞINA taban ayarın üzerine ekleyip VALID uyumunu yazar.
    # Neden tek tek: Hangi kuralın ne kazandırdığı ayrı görülsün; sonra en iyileri birleştirilir.
    taban = {"conf_koli": 0.25, "conf_hasar": {"ezik": 0.25, "yirtik": 0.25, "islak": 0.25},
             "koli_secimi": "en_guvenli", "yedek_genisletme": None, "kucultme": 0.0}
    satirlar = degerlendir(onbellek, taban)[0]
    print(f"Taban çizgisi (n={len(satirlar)})  {ozet(satirlar)}")

    print("\na) Sınıfa özel güven eşiği (koli 0,25 sabit)")
    for hedef in (["yirtik"], ["ezik", "yirtik", "islak"]):
        for c in (0.20, 0.15, 0.10):
            ayar = {**taban, "conf_hasar": {**taban["conf_hasar"], **{s: c for s in hedef}}}
            print(f"  {'+'.join(hedef):<18} {c:.2f}  {ozet(degerlendir(onbellek, ayar)[0])}")

    print("\nb) Yedek koli (hasarı kapsayan kutu, her yönde genişletme oranı)")
    for g in (0.0, 0.25, 0.5, 1.0):
        print(f"  genişletme {g:4.2f}       {ozet(degerlendir(onbellek, {**taban, 'yedek_genisletme': g})[0])}")

    print("\nc) Hasar kutusunu kenarlardan küçültme (V_ref orijinal kutunun dışından)")
    for k in (0.05, 0.10, 0.15, 0.20):
        print(f"  küçültme {k:4.2f}         {ozet(degerlendir(onbellek, {**taban, 'kucultme': k})[0])}")


OLASI_ADAYLARI = [0.05, 0.10, 0.15]


def olasi_esik_tara(onbellek):
    # Ne yapar: Her olası hasar eşiği için iki oranı VALID'de ölçer (test kümesine BAKILMAZ):
    #   yanlış uyarı  = hasarsız (etiketinde hasar yok) kolilerin kaçında "olası hasar" uyarısı çıkıyor,
    #   yakalanan     = hasarı tamamen kaçırılan hasarlı kolilerin kaçında uyarı çıkıyor
    #                   (ve uyarı kutusu gerçek bir hasar kutusuna değiyor mu).
    # Neden: Eşik düştükçe daha çok kaçırma yakalanır ama sağlam kolilerde boş yere uyarı artar; denge seçilir.
    print(f"\n{'eşik':>5} | {'yanlış uyarı (hasarsız koli)':>28} | {'yakalanan kaçırma':>18} | {'doğru yerde':>12}")
    for esik in OLASI_ADAYLARI:
        ayar = dict(varsayilan_ayar(), olasi_esik=esik)
        hasarsiz = uyarili = kacirilan = yakalanan = dogru_yer = 0
        for kayit in onbellek:
            goruntu = goruntu_oku(kayit["resim"])
            h, w = goruntu.shape[:2]
            etiket_koliler, etiket_atama = hasarlari_kolilere_ata(kutulari_oku(kayit["etiket"], w, h))
            tahminler = kolileri_degerlendir(goruntu, kayit["tahmin"], ayar)
            for i, koli in enumerate(etiket_koliler):
                en_iyi = max(tahminler, key=lambda t: iou(koli, t["koli"]), default=None)
                if en_iyi is None or iou(koli, en_iyi["koli"]) < ESLESME_IOU_ESIGI:
                    continue                          # koli kaçırıldıysa uyarı da gösterilemez
                if not etiket_atama[i]:
                    hasarsiz += 1
                    uyarili += bool(en_iyi["olasi"])
                elif not en_iyi["hasarlar"]:
                    kacirilan += 1
                    yakalanan += bool(en_iyi["olasi"])
                    gercekler = [tuple(a[1:]) for a in etiket_atama[i]]
                    dogru_yer += any(kesisim(o["kutu"], g) is not None for o in en_iyi["olasi"] for g in gercekler)
        print(f"{esik:5.2f} | {uyarili:3}/{hasarsiz:3} = %{100 * uyarili / max(hasarsiz, 1):5.1f}"
              f"{'':9} | {yakalanan:3}/{kacirilan:3} = %{100 * yakalanan / max(kacirilan, 1):5.1f} | {dogru_yer:3}/{kacirilan:3}")


def ornekleri_kaydet(adaylar):
    # Ne yapar: 3 doğru (her dereceden bir) + 3 hatalı (her hata nedeninden bir) örneğin çizimini kaydeder.
    klasor = os.path.join(CIKTI_KLASORU, "ornekler")
    os.makedirs(klasor, exist_ok=True)
    secilen, gorulen = [], set()
    for aday in adaylar:
        satir = aday[0]
        anahtar = ("dogru", satir["gercek_derece"]) if not satir["hata_nedeni"] else ("yanlis", satir["hata_nedeni"])
        if anahtar not in gorulen and sum(g[0] == anahtar[0] for g in gorulen) < ORNEK_SAYISI // 2:
            gorulen.add(anahtar)
            secilen.append(aday)
    ascii_tablo = str.maketrans("çğıöşüÇĞİÖŞÜ ", "cgiosuCGIOSU_")    # dosya adında Türkçe karakter olmasın
    for satir, goruntu, tahminler in secilen:
        durum = "dogru" if not satir["hata_nedeni"] else "yanlis_" + satir["hata_nedeni"].translate(ascii_tablo)
        goruntu_yaz(os.path.join(klasor, f"{durum}_{satir['gercek_derece']}_{satir['ad'][:35]}.jpg"),
                    ciz(goruntu, tahminler))
    return len(secilen)


def csv_yaz(yol, satirlar):
    with open(yol, "w", newline="", encoding="utf-8-sig") as f:      # -sig: Excel Türkçe karakteri doğru açsın
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), delimiter=";")
        yazici.writeheader()
        yazici.writerows(satirlar)


def main():
    ayrac = argparse.ArgumentParser(description="Uçtan uca: YOLO + hasar şiddeti")
    ayrac.add_argument("--resim", help="tek fotoğraf yolu")
    ayrac.add_argument("--ayar-tara", action="store_true", help="iyileştirmeleri VALID kümesinde tek tek dene")
    ayrac.add_argument("--degerlendir", action="store_true", help="seçilen ayarla uyumu ölç")
    ayrac.add_argument("--olasi-tara", action="store_true", help="olası hasar eşiğini VALID'de karşılaştır")
    ayrac.add_argument("--bolum", default="valid", choices=["valid", "test"])
    ayrac.add_argument("--veri", default=hasar_siddet.VARSAYILAN_VERI, help="veri/ altındaki klasör (eski etiketler: birlesik)")
    arg = ayrac.parse_args()
    # degerlendirilecekler() klasörü hasar_siddet modülünden okur; ikisi aynı veriye baksın
    hasar_siddet.VERI_KLASORU = os.path.join(PROJE_KOKU, "veri", arg.veri)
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
        return

    model = model_yukle()
    if arg.ayar_tara:
        ayar_tara(tahminleri_onbellekle("valid", model))      # test kümesine BAKILMAZ
    if arg.olasi_tara:
        olasi_esik_tara(tahminleri_onbellekle("valid", model))  # test kümesine BAKILMAZ
    if arg.degerlendir:
        satirlar, adaylar = degerlendir(tahminleri_onbellekle(arg.bolum, model), varsayilan_ayar(), ornek_topla=True)
        print(f"\n{arg.bolum} ({len(satirlar)} hasarlı koli): {ozet(satirlar)}")
        csv_yolu = os.path.join(CIKTI_KLASORU, f"{arg.bolum}_uctan_uca.csv")
        csv_yaz(csv_yolu, satirlar)
        print(f"CSV: {csv_yolu}")
        if arg.bolum == "test":
            print(f"{ornekleri_kaydet(adaylar)} örnek görsel: {os.path.join(CIKTI_KLASORU, 'ornekler')}")


if __name__ == "__main__":
    main()
