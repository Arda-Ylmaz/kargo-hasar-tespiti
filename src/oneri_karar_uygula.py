"""
Görsel ön kontrol kararlarını (veri/koli_kararlari.txt) onay dosyalarına çevirir.

Karar dosyası, önizleme sayfalarındaki numaralara göre yazılmıştır (oneri_onizleme.py):
  <no> ok          -> (elenmiş) önerilerin hepsi onaylanır
  <no> sil 0.53    -> güveni 0,53 olan kutu silinir, kalanlar onaylanır
  <no> el          -> dokunulmaz; öğrenci oneri_kontrol.py ile düzeltir

Onaylananlar veri/koli_onaylari/{bolum}/{ad}.txt olarak yazılır. oneri_kontrol.py onaylı
görüntüleri atladığı için araç açıldığında yalnızca "el" görüntüleri kalır.

Kullanım:   python src/oneri_karar_uygula.py
"""

import os

from oneri_kontrol import ELENMIS_KLASORU, gorev_listesi, onaylari_yaz, onay_yolu, onerileri_oku

PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KARAR_DOSYASI = os.path.join(PROJE_KOKU, "veri", "koli_kararlari.txt")
GUVEN_BASAMAGI = 2              # önizlemede güven 2 basamakla yazılıydı -> eşleştirme de 2 basamakla


def kararlari_oku():
    kararlar = {}
    with open(KARAR_DOSYASI, encoding="utf-8") as f:
        for satir in f:
            if not satir.strip() or satir.startswith("#"):
                continue
            parca = satir.split()
            kararlar[int(parca[0])] = (parca[1], [float(p) for p in parca[2:]])
    return kararlar


def main():
    gorevler = gorev_listesi()                    # önizleme ile aynı sıra -> numara = sıra + 1
    kararlar = kararlari_oku()
    sayac = {"ok": 0, "sil": 0, "el": 0, "eslesmedi": 0, "zaten_onayli": 0}

    for numara, (bolum, ad, _) in enumerate(gorevler, start=1):
        karar, silinecekler = kararlar[numara]
        if karar == "el":
            sayac["el"] += 1
            continue
        if os.path.exists(onay_yolu(bolum, ad)):
            sayac["zaten_onayli"] += 1             # öğrencinin kararı varsa üzerine yazma
            continue
        kutular = onerileri_oku(os.path.join(ELENMIS_KLASORU, bolum, ad + ".txt"))
        for guven in silinecekler:
            eslesen = [k for k in kutular if round(k[4], GUVEN_BASAMAGI) == guven]
            if len(eslesen) != 1:                 # bulunamadı ya da belirsiz -> öğrenciye bırak
                print(f"#{numara}: {guven} güvenli kutu tek değil ({len(eslesen)}), öğrenciye bırakıldı")
                sayac["eslesmedi"] += 1
                break
            kutular.remove(eslesen[0])
        else:
            onaylari_yaz(onay_yolu(bolum, ad), kutular)
            sayac[karar] += 1

    print(sayac)


if __name__ == "__main__":
    main()
