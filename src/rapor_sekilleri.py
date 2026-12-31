"""
Final raporunun şekillerini üretir: sonuclar/rapor_sekilleri/. Yeni ölçüm yapmaz; kayıtlı CSV'leri ve
hasar_siddet.py'nin seçili ayarlarını çizer.

Önce: python src/ek_olcumler.py (ablasyon, ezik-kaynak), hasar_siddet.py ve tahmin_akisi.py çıktıları hazır olmalı.
Kullanım: python src/rapor_sekilleri.py
"""

import csv
import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")                                  # ekran penceresi açmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np

import ek_olcumler as ek
import hasar_siddet as hs
from goruntu_kontrol import goruntu_oku

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
SONUC = os.path.join(hs.PROJE_KOKU, "sonuclar")
CIKTI = os.path.join(SONUC, "rapor_sekilleri")
EGITIM_CSV = os.path.join(hs.PROJE_KOKU, "veri", "sonuc_egitim3", "egitimler", "egitim3a_v8s_temiz", "results.csv")
ARA_ADIM_ORNEGI = "kargo-ana-set__-2023-01-16-7-24-17"  # testten, derecesi doğru bulunan ıslak koli
DOGRU_ORNEK = "dogru_orta_*"
HATALI_ORNEK = "yanlis_oran_sapmasi_*"
COZUNURLUK = 220                                       # dpi: A4'te basılınca yazılar net kalsın
DERECE_YAZI = {"hafif": "hafif", "orta": "orta", "agir": "ağır"}
MAVI, TURUNCU, GRI = "#1f5fa8", "#d9730d", "#555555"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def virgul(sayi, basamak=1):
    return f"{sayi:.{basamak}f}".replace(".", ",")      # Türkçe ondalık ayırıcı


def csv_oku(yol, ayirici=";"):
    with open(yol, encoding="utf-8-sig") as f:
        return [{k.strip(): v.strip() for k, v in s.items()} for s in csv.DictReader(f, delimiter=ayirici)]


def kaydet(sekil, ad):
    sekil.savefig(os.path.join(CIKTI, ad), dpi=COZUNURLUK, bbox_inches="tight", facecolor="white")
    plt.close(sekil)
    print(ad)


# ----------------------------------------------------------------------------
# ŞEKİLLER
# ----------------------------------------------------------------------------
def akis_diyagrami():
    # Üst satır: tespit ve hazırlık (soldan sağa). Alt satır: ölçüm ve karar (sağdan sola).
    kutular = [(0, 1, "Kargo\nfotoğrafı", "#eeeeee"),
               (1, 1, "YOLOv8s\nnesne tespiti\n(koli + hasar kutusu)", "#d6e6f7"),
               (2, 1, "Hasar kutusu\nHSV → V kanalı", "#fdebd3"),
               (3, 1, "Gauss filtresi\n(5×5)", "#fdebd3"),
               (3, 0, "Global eşikleme\n|V − V_ref| > 30", "#fdebd3"),
               (2, 0, "Morfoloji\naçma 5×5\nkapama 9×9", "#fdebd3"),
               (1, 0, "Oran =\nhasarlı piksel /\nkoli kutusu alanı", "#dff0dc"),
               (0, 0, "Derece kuralı\n< %10 hafif\n%10–30 orta\n> %30 ağır", "#dff0dc")]
    en, boy, dx, dy = 2.15, 1.15, 2.6, 1.8
    sekil, eksen = plt.subplots(figsize=(9.2, 3.6))
    for x, y, yazi, renk in kutular:
        eksen.add_patch(plt.Rectangle((x * dx, y * dy), en, boy, facecolor=renk, edgecolor="#333333", linewidth=1.2))
        eksen.text(x * dx + en / 2, y * dy + boy / 2, yazi, ha="center", va="center", fontsize=9.5)
    for (x1, y1, *_), (x2, y2, *_) in zip(kutular, kutular[1:]):
        if y1 != y2:
            bas, son = (x1 * dx + en / 2, dy), (x2 * dx + en / 2, boy)
        elif x2 > x1:
            bas, son = (x1 * dx + en, y1 * dy + boy / 2), (x2 * dx, y2 * dy + boy / 2)
        else:
            bas, son = (x1 * dx, y1 * dy + boy / 2), (x2 * dx + en, y2 * dy + boy / 2)
        eksen.annotate("", xy=son, xytext=bas, arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 1.5})
    eksen.set_xlim(-0.1, 3 * dx + en + 0.1)
    eksen.set_ylim(-0.1, dy + boy + 0.1)
    eksen.axis("off")
    kaydet(sekil, "akis.png")


def ara_adimlar():
    # Neden etiket kutusu: H3 doğrulaması etiket kutularıyla yapıldı; şekil o hesabın aynısını gösterir.
    k = next(k for k in ek.kolileri_yukle(ek.H3_VERISI, "test") if k["ad"].startswith(ARA_ADIM_ORNEGI))
    yol = glob.glob(os.path.join(ek.H3_VERISI, "test", "images", glob.escape(k["ad"]) + ".*"))[0]
    goruntu = goruntu_oku(yol)
    a = hs.kutu_ara_adimlari(goruntu, k["hasarlar"][0][1:], hs.saglam_referans(k["v_gauss"], k["koli"], k["hasarlar"]))
    x1, y1, x2, y2 = k["koli"]
    koli = cv2.cvtColor(goruntu[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)

    def boya(maske):
        cikti = koli.copy()
        cikti[maske > 0] = (0.5 * cikti[maske > 0] + [127, 0, 0]).astype(np.uint8)
        return cikti
    sistem, cokgen = ek.sistem_maskesi(k), k["gercek_maske"]
    s, g, i = ek.oran(sistem), ek.oran(cokgen), ek.maske_iou(sistem, cokgen)
    adimlar = [(cv2.cvtColor(a["renkli"], cv2.COLOR_BGR2RGB), "1) Hasar kutusu (ıslak)"), (a["v"], "2) HSV – V kanalı"),
               (a["gauss"], "3) Gauss (5×5)"), (a["fark"], f"4) |V − V_ref|, V_ref = {a['v_ref']:.0f}"),
               (a["ham"], f"5) Eşik: fark > {a['esik']}"), (a["temiz"], "6) Açma + kapama")]
    sekil = plt.figure(figsize=(9, 6.6))
    izgara = sekil.add_gridspec(3, 6, height_ratios=[1, 1, 2.6], hspace=0.28, wspace=0.12)
    for no, (resim, baslik) in enumerate(adimlar):
        eksen = sekil.add_subplot(izgara[no // 3, 2 * (no % 3):2 * (no % 3) + 2])
        eksen.imshow(resim, cmap="gray")
        eksen.set_title(baslik, fontsize=11)
        eksen.axis("off")
    for no, (maske, baslik) in enumerate([
            (sistem, f"7) Sistem maskesi: %{virgul(s)} → {DERECE_YAZI[hs.derece(s)]}"),
            (cokgen, f"8) Çokgen etiketi: %{virgul(g)} → {DERECE_YAZI[hs.derece(g)]}")]):
        eksen = sekil.add_subplot(izgara[2, 3 * no:3 * no + 3])
        eksen.imshow(boya(maske))
        eksen.set_title(baslik, fontsize=11)
        eksen.axis("off")
    print(f"ara adım örneği: sistem %{s:.2f}, çokgen %{g:.2f}, IoU {i:.3f}")
    kaydet(sekil, "ara_adimlar.png")


def matris_ciz(eksen, matris, satir_adlari, sutun_adlari):
    # Renk satır içi orana göre: az örnekli sınıf da okunabilsin. Hücrede adet yazar.
    toplam = matris.sum(axis=1, keepdims=True)
    oran = matris / np.maximum(toplam, 1)
    eksen.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    for i in range(matris.shape[0]):
        for j in range(matris.shape[1]):
            bos = satir_adlari[i] == "arka plan" and sutun_adlari[j] == "arka plan"
            eksen.text(j, i, "–" if bos else str(matris[i, j]), ha="center", va="center", fontsize=13,
                       color="white" if oran[i, j] > 0.55 else "black")
    eksen.set_xticks(range(len(sutun_adlari)), sutun_adlari)
    eksen.set_yticks(range(len(satir_adlari)), satir_adlari)


def h3_karisiklik():
    satirlar = csv_oku(os.path.join(SONUC, "h3", "test_global_oranlar.csv"))
    sekil, eksen = plt.subplots(figsize=(4.2, 3.7))
    adlar = [DERECE_YAZI[d] for d in hs.DERECELER]
    matris_ciz(eksen, hs.karisiklik_matrisi(satirlar), adlar, adlar)
    eksen.set_xlabel("Sistemin derecesi")
    eksen.set_ylabel("Gerçek derece (çokgen)")
    kaydet(sekil, "h3_karisiklik.png")


def yolo_karisiklik():
    satirlar = csv_oku(os.path.join(SONUC, "h2", "karisiklik_3a_test.csv"))
    matris = np.array([[int(v) for k, v in s.items() if k in hs.SINIF_ADLARI + ["arka_plan"]] for s in satirlar])
    adlar = ["koli", "ezik", "yırtık", "ıslak", "arka plan"]
    sekil, eksen = plt.subplots(figsize=(5.4, 4.6))
    matris_ciz(eksen, matris, adlar, adlar)
    eksen.set_xlabel("Tahmin edilen (arka plan = kaçırıldı)")
    eksen.set_ylabel("Gerçek (arka plan = sahte kutu)")
    kaydet(sekil, "yolo_karisiklik_test.png")


def egitim_egrileri():
    satirlar = csv_oku(EGITIM_CSV, ",")
    tur = [int(s["epoch"]) for s in satirlar]
    sutun = lambda ad: [float(s[ad]) for s in satirlar]
    sekil, eksenler = plt.subplots(1, 3, figsize=(10, 3.2))
    for eksen, kayip, baslik in ((eksenler[0], "box_loss", "Kutu kaybı"), (eksenler[1], "cls_loss", "Sınıf kaybı")):
        eksen.plot(tur, sutun(f"train/{kayip}"), color=MAVI, label="eğitim")
        eksen.plot(tur, sutun(f"val/{kayip}"), color=TURUNCU, linestyle="--", label="doğrulama")
        eksen.set_title(baslik)
        eksen.legend(frameon=False)
    eksenler[2].plot(tur, sutun("metrics/mAP50(B)"), color=MAVI)
    eksenler[2].set_title("Doğrulama mAP@0,5")
    eksenler[2].set_ylim(0, 0.65)
    eksenler[2].axhline(0.60, color=GRI, linestyle=":")
    eksenler[2].text(1, 0.61, "hedef: 0,60 (test)", fontsize=9, color=GRI)
    for eksen in eksenler:
        eksen.set_xlabel("Tur (epoch)")
        eksen.grid(alpha=0.3)
        eksen.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    sekil.tight_layout()
    kaydet(sekil, "egitim_egrileri.png")


def esik_duyarliligi():
    satirlar = csv_oku(os.path.join(SONUC, "h3", "esik_duyarliligi_train_valid.csv"))
    t = [int(s["T"]) for s in satirlar]
    sekil, eksenler = plt.subplots(1, 2, figsize=(8.6, 3.1))
    for eksen, sutun, baslik, basamak in ((eksenler[0], "derece_uyumu_%", "Derece uyumu (%)", 0),
                                          (eksenler[1], "ort_maske_IoU", "Ortalama maske IoU", 2)):
        eksen.plot(t, [float(s[sutun]) for s in satirlar], color=MAVI, marker="o")
        eksen.axvline(hs.GLOBAL_ESIK, color=TURUNCU, linestyle="--")
        eksen.set_title(baslik)
        eksen.set_xlabel("Eşik T")
        eksen.set_xticks(t)
        eksen.grid(alpha=0.3)
        eksen.yaxis.set_major_formatter(lambda v, _, b=basamak: virgul(v, b))
    eksenler[1].set_yticks([0.45, 0.50, 0.55, 0.60])
    eksenler[0].text(hs.GLOBAL_ESIK + 0.8, 74.5, "seçilen T = 30", color=TURUNCU, fontsize=9)
    sekil.tight_layout()
    kaydet(sekil, "esik_duyarliligi.png")


def uctan_uca_ornekler():
    satirlar = csv_oku(os.path.join(SONUC, "uctan_uca", "test_uctan_uca.csv"))
    sekil, eksenler = plt.subplots(1, 2, figsize=(9.5, 5))
    for eksen, desen, durum in zip(eksenler, (DOGRU_ORNEK, HATALI_ORNEK), ("(a) Doğru", "(b) Hatalı")):
        yol = glob.glob(os.path.join(SONUC, "uctan_uca", "ornekler", desen))[0]
        ad = os.path.splitext(os.path.basename(yol))[0]
        ad = ad[ad.index("kargo-"):]
        s = next(s for s in satirlar if s["ad"].startswith(ad))
        eksen.imshow(cv2.cvtColor(goruntu_oku(yol), cv2.COLOR_BGR2RGB))
        eksen.set_title(f"{durum}: sistem %{virgul(float(s['oran']))} {DERECE_YAZI[s['sistem_derece']]}, "
                        f"gerçek %{virgul(float(s['gercek']))} {DERECE_YAZI[s['gercek_derece']]}", fontsize=11)
        eksen.axis("off")
        print(desen, s)
    sekil.tight_layout()
    kaydet(sekil, "uctan_uca_ornek.png")


def main():
    os.makedirs(CIKTI, exist_ok=True)
    for ciz in (akis_diyagrami, ara_adimlar, h3_karisiklik, yolo_karisiklik, egitim_egrileri, esik_duyarliligi,
                uctan_uca_ornekler):
        ciz()


if __name__ == "__main__":
    main()
