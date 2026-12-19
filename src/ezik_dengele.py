"""
3b eğitimi için ezik dengeli TRAIN listesi üretir (veri/birlesik_temiz/train_3b.txt).

Sorun (dağılım farkı): train'deki 204 ezik kutusunun 172'si (%84) aynı depo kamerasının (kargo-ezik-set)
birbirine çok benzeyen video karelerinden geliyor; test'teki 37 ezik kutusunun 28'i ise yakın çekim koli
fotoğraflarında (kargo-hasar). Model eziği "o depo sahnesi" olarak öğreniyor, yakın çekimde tanıyamıyor.

Çözüm (yalnızca TRAIN; valid/test ve bölme aynen kalır):
  1) Depo kamerası ezik karelerini sahne grubu içinde seyrekleştir (neredeyse aynı karelerin çoğu bilgi taşımaz).
  2) Yakın çekim ezikli görüntüleri listeye birden çok kez yaz (oversampling).
Görüntü kopyalanmaz: YOLO, train için klasör yerine görüntü yolu listesi (txt) kabul eder; aynı satır
birden çok kez yazılırsa o görüntü her turda o kadar kez görülür.

Kullanım:  python src/ezik_dengele.py
Teori: kavram_rehberi.md bölüm 9e (dağılım farkı, oversampling)
"""

import os
from collections import Counter, defaultdict

from goruntu_kontrol import benzer_gruplar, fark_karmasi, goruntu_oku

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(PROJE_KOKU, "veri", "birlesik_temiz")
CIKTI_LISTESI = os.path.join(VERI, "train_3b.txt")

EZIK_SINIF_NO = 1
DEPO_KAMERASI_KAYNAGI = "kargo-ezik-set"     # tek depo kamerasının video kareleri

# Ne yapar: Depo ezik kareleri sahne grubunda sıralanır, her N'inci kare tutulur.
# Neden 2: Kareler ardışık ve neredeyse aynı; yarısını atmak çeşitliliği az, tekrarı çok azaltır.
#   3'te depo eziği 50'ye iner, modelin depo sahnesindeki eziği de unutma riski artar.
SEYREKLESTIRME_ADIMI = 2

# Ne yapar: Yakın çekim ezikli bir görüntü listeye bu kadar kez yazılır.
# Neden 3: 31 görüntü x 3 = 93 görünme; depo tarafı (~75) ile yaklaşık eşit olur (%55 yakın çekim).
#   Daha fazlası aynı 31 görüntünün ezberlenmesine (aşırı öğrenme) yol açar.
YAKIN_CEKIM_TEKRAR = 3

# Ne yapar: Parmak izleri arasındaki Hamming uzaklığı bu değer veya altındaysa aynı sahne grubu.
# Neden 16 (bölmedeki 8 değil): Bölmede amaç sızıntıyı önlemekti, burada amaç aynı depo sahnesinin
#   karelerini seyreltmek ve iş yalnızca train içinde. 8'de 149 kare 111 gruba dağılıyor (çoğu tek kare,
#   seyrekleştirme yalnızca 28 kare atıyor); 16'da 76 grup, en büyüğü 15 kare; 20'de 34 karelik gruplar
#   farklı sahneleri karıştırmaya başlıyor.
BENZERLIK_ESIGI = 16


def ezik_var_mi(etiket_yolu):
    # Ne yapar: Etiket dosyasında en az bir ezik kutusu var mı?
    with open(etiket_yolu, encoding="utf-8") as f:
        return any(s.split()[:1] == [str(EZIK_SINIF_NO)] for s in f)


def kaynak(dosya):
    return dosya.split("__")[0]


def depo_karelerini_seyreklestir(depo_dosyalari, resim_klasoru):
    # Ne yapar: Depo ezik karelerini dHash ile sahne gruplarına ayırır, her grupta ad sırasıyla
    #   her SEYREKLESTIRME_ADIMI'ncı kareyi tutar. Dönüş: tutulan dosya adları.
    # Neden grup içinde: Gruptan habersiz "her 2. dosya" farklı sahnelerin tek örneğini de silebilirdi.
    karmalar = [fark_karmasi(goruntu_oku(os.path.join(resim_klasoru, d))) for d in depo_dosyalari]
    gruplar = defaultdict(list)
    for dosya, no in zip(depo_dosyalari, benzer_gruplar(karmalar, BENZERLIK_ESIGI)):
        gruplar[no].append(dosya)
    tutulan = []
    for uyeler in gruplar.values():
        tutulan += sorted(uyeler)[::SEYREKLESTIRME_ADIMI]       # tek kareli grup her zaman tutulur
    return tutulan, len(gruplar)


def main():
    resim_klasoru = os.path.join(VERI, "train", "images")
    etiket_klasoru = os.path.join(VERI, "train", "labels")
    resimler = sorted(os.listdir(resim_klasoru))

    depo_ezik, yakin_ezik, diger = [], [], []
    for resim in resimler:
        etiket = os.path.join(etiket_klasoru, os.path.splitext(resim)[0] + ".txt")
        if os.path.exists(etiket) and ezik_var_mi(etiket):
            (depo_ezik if kaynak(resim) == DEPO_KAMERASI_KAYNAGI else yakin_ezik).append(resim)
        else:
            diger.append(resim)

    depo_tutulan, grup_sayisi = depo_karelerini_seyreklestir(depo_ezik, resim_klasoru)
    liste = diger + depo_tutulan + yakin_ezik * YAKIN_CEKIM_TEKRAR

    # "./" ile başlayan yol, listenin bulunduğu klasöre göre çözülür -> Colab'da da çalışır
    with open(CIKTI_LISTESI, "w", encoding="utf-8") as f:
        f.write("\n".join(f"./train/images/{r}" for r in liste) + "\n")

    print(f"Depo kamerası ezikli kare : {len(depo_ezik)} ({grup_sayisi} sahne grubu) -> {len(depo_tutulan)} tutuldu")
    print(f"Yakın çekim ezikli görüntü: {len(yakin_ezik)} x {YAKIN_CEKIM_TEKRAR} = {len(yakin_ezik) * YAKIN_CEKIM_TEKRAR} görünme")
    print(f"Ezikli görünmelerde yakın çekim payı: "
          f"%{100 * len(yakin_ezik) * YAKIN_CEKIM_TEKRAR / (len(depo_tutulan) + len(yakin_ezik) * YAKIN_CEKIM_TEKRAR):.0f}"
          f" (önce %{100 * len(yakin_ezik) / (len(depo_ezik) + len(yakin_ezik)):.0f})")
    print(f"Train listesi: {len(resimler)} görüntü -> {len(liste)} satır ({Counter(map(kaynak, liste))})")
    print(f"Yazıldı: {CIKTI_LISTESI}")


if __name__ == "__main__":
    main()
