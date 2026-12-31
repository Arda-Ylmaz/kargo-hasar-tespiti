"""
H4 — Basit arayüz (Tkinter): fotoğraf seç -> kutular, tür, derece + tablo + ara adımlar.

Bu dosyada HESAP YOK. Tüm görüntü işleme ve tespit src/tahmin_akisi.py ve src/hasar_siddet.py'dedir;
arayüz yalnızca o fonksiyonları çağırır ve sonucu gösterir. Böylece komut satırı, test değerlendirmesi
ve arayüz birebir aynı sonucu verir.

Kullanım:  python src/arayuz.py
Teori: kavram_rehberi.md bölüm 9f (arayüz / hesap ayrımı, olay döngüsü)
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import tahmin_akisi

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ne yapar: Kullanılan YOLO ağırlıkları (model değişimi yalnızca bu satırla yapılır).
# Neden 3a: VALID'de seçildi (sonuclar/egitim3/valid_secim.csv). 2b ile farklar gürültü düzeyinde
#   (mAP 0,501 / 0,490; uçtan uca %64,5 / %63,1 = 2 koli); 3a temiz etiketle eğitildi, 2b sahte koli etiketleriyle.
MODEL_YOLU = os.path.join(PROJE_KOKU, "veri", "sonuc_egitim3", "egitimler", "egitim3a_v8s_temiz", "weights", "best.pt")

PENCERE_BASLIGI = "Kargo Hasar Tespiti ve Şiddet Derecesi"
GORSEL_MAKS_GENISLIK = 760      # sol paneldeki görselin en büyük boyutu (piksel); oran korunur
GORSEL_MAKS_YUKSEKLIK = 560
ARA_PANEL_YUKSEKLIGI = 220      # ara adım penceresinde her panelin yüksekliği
ARA_PANEL_EN_AZ_GENISLIK = 120  # çok dar kutular okunamaz olmasın
MASKE_ACIKLAMASI = "beyaz = hasar (fark > T), siyah = sağlam karton"
ANA_GORSEL_ACIKLAMASI = ("kırmızı = hasarlı piksel  ·  turuncu kesikli = olası hasar (dereceye katılmaz)  ·  "
                         "Satır seçip \"Ara adımları göster\" ile o hasarın adımlarını açın.")
# Ne yapar: Kesin hasar kutusu yoksa başlıkta yazan metin.
# Neden "HASARSIZ" değil: model hasarı bulamamış olabilir; bulamadı ≠ koli kesin sağlam.
HASAR_YOK_YAZISI = "Hasar tespit edilmedi"
OLASI_UYARI_YAZISI = "⚠ Olası hasar var, elle kontrol edin"
OLASI_DERECE_YAZISI = "olası (elle kontrol)"
OLASI_RENGI = "#ef6c00"
DOSYA_TURLERI = [("Görüntüler", "*.jpg *.jpeg *.png *.bmp"), ("Tüm dosyalar", "*.*")]

DERECE_RENKLERI = {"hafif": "#2e7d32", "orta": "#ef6c00", "agir": "#c62828", "hasarsiz": "#455a64"}
DERECE_YAZILARI = {"hafif": "HAFİF", "orta": "ORTA", "agir": "AĞIR", "hasarsiz": "HASAR TESPİT EDİLMEDİ"}


def bgr_den_tk(goruntu, maks_genislik, maks_yukseklik):
    # Ne yapar: OpenCV (BGR, NumPy) görüntüsünü, oranı koruyarak küçültüp Tkinter'ın gösterebileceği hale getirir.
    # Neden RGB'ye çeviriyoruz: OpenCV kanalları B-G-R sırasıyla tutar, Pillow R-G-B bekler.
    if goruntu.ndim == 2:
        goruntu = cv2.cvtColor(goruntu, cv2.COLOR_GRAY2BGR)
    resim = Image.fromarray(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB))
    resim.thumbnail((maks_genislik, maks_yukseklik))
    return ImageTk.PhotoImage(resim)


class HasarArayuzu:
    def __init__(self, kok):
        self.kok = kok
        self.model = None               # ilk fotoğrafta yüklenir (pencere hemen açılsın)
        self.resim_yolu = None
        self.koli = None                # tahmin_et'in döndürdüğü koli kaydı
        self._tk_resimleri = []         # Tkinter görüntüleri referans tutulmazsa ekrandan silinir

        kok.title(PENCERE_BASLIGI)
        self._ust_seridi_kur()
        self._govdeyi_kur()

    # ------------------------------------------------------------------ yerleşim
    def _ust_seridi_kur(self):
        serit = ttk.Frame(self.kok, padding=8)
        serit.pack(side="top", fill="x")
        ttk.Button(serit, text="Fotoğraf Seç", command=self.fotograf_sec).pack(side="left")
        self.ara_butonu = ttk.Button(serit, text="Ara adımları göster", command=self.ara_adimlari_goster,
                                     state="disabled")
        self.ara_butonu.pack(side="left", padx=8)
        self.durum = ttk.Label(serit, text="Bir fotoğraf seçin.")
        self.durum.pack(side="left", padx=8)

    def _govdeyi_kur(self):
        govde = ttk.Frame(self.kok, padding=8)
        govde.pack(side="top", fill="both", expand=True)

        # Sol: çizilmiş görsel
        self.gorsel = ttk.Label(govde, relief="sunken", anchor="center")
        self.gorsel.pack(side="left", padx=(0, 8))
        self.gorsel.configure(width=GORSEL_MAKS_GENISLIK // 8)   # boş pencere çok dar olmasın

        # Sağ: genel derece + tablo
        sag = ttk.Frame(govde)
        sag.pack(side="left", fill="both", expand=True)
        self.genel = tk.Label(sag, text="—", font=("Segoe UI", 20, "bold"), fg="white",
                              bg=DERECE_RENKLERI["hasarsiz"], padx=12, pady=8)
        self.genel.pack(side="top", fill="x")
        # Olası hasar uyarısı: yalnızca olası kutu varsa görünür (pack / pack_forget)
        self.uyari = tk.Label(sag, text=OLASI_UYARI_YAZISI, font=("Segoe UI", 12, "bold"), fg="white",
                              bg=OLASI_RENGI, padx=8, pady=4)
        self.genel_alt = ttk.Label(sag, text="", padding=(0, 4))
        self.genel_alt.pack(side="top", anchor="w")

        sutunlar = ("tur", "guven", "oran", "derece")
        self.tablo = ttk.Treeview(sag, columns=sutunlar, show="headings", height=12, selectmode="browse")
        for sutun, baslik, genislik in zip(sutunlar, ("Tür", "Güven", "Hasar oranı %", "Derece"), (80, 60, 100, 140)):
            self.tablo.heading(sutun, text=baslik)
            self.tablo.column(sutun, width=genislik, anchor="center")
        self.tablo.tag_configure("olasi", foreground=OLASI_RENGI)
        self.tablo.pack(side="top", fill="both", expand=True)
        ttk.Label(sag, text=ANA_GORSEL_ACIKLAMASI, foreground="#555", wraplength=400).pack(side="top", anchor="w", pady=(4, 0))

    # ------------------------------------------------------------------ olaylar
    def fotograf_sec(self):
        # Ne yapar: Dosya seçtirir ve sonucu gösterir (olay döngüsü bu fonksiyonu butona basılınca çağırır).
        yol = filedialog.askopenfilename(title="Kargo fotoğrafı seç", filetypes=DOSYA_TURLERI)
        if yol:
            self.goster(yol)

    def goster(self, yol):
        # Ne yapar: tahmin_akisi.tahmin_et'i çağırır; görsel, tablo ve genel dereceyi doldurur.
        self.kok.config(cursor="watch")
        self.durum.config(text="Hesaplanıyor…")
        self.kok.update_idletasks()
        try:
            if self.model is None:
                self.model = tahmin_akisi.model_yukle(MODEL_YOLU)
            sonuclar, mesaj, cizim = tahmin_akisi.tahmin_et(yol, model=self.model)
        except FileNotFoundError as hata:
            messagebox.showerror("Dosya açılamadı", f"{hata}\n\nGeçerli bir görüntü dosyası (jpg, png) seçin.")
            return
        except Exception as hata:                         # beklenmeyen hata: arayüz çökmesin, kullanıcı görsün
            messagebox.showerror("Hata", f"Beklenmeyen hata:\n{hata}")
            return
        finally:
            self.kok.config(cursor="")

        self.resim_yolu = yol
        self.koli = sonuclar[0] if sonuclar else None
        self._gorseli_koy(cizim)
        self._tabloyu_doldur()
        self.durum.config(text=os.path.basename(yol))
        if self.koli is None:
            messagebox.showwarning("Koli bulunamadı", mesaj)
        elif not self.koli["hasarlar"] and self.koli["olasi"]:
            messagebox.showwarning(HASAR_YOK_YAZISI, mesaj)
        elif not self.koli["hasarlar"]:
            messagebox.showinfo(HASAR_YOK_YAZISI, mesaj)

    def _gorseli_koy(self, cizim):
        tk_resim = bgr_den_tk(cizim, GORSEL_MAKS_GENISLIK, GORSEL_MAKS_YUKSEKLIK)
        self._tk_resimleri = [tk_resim]
        self.gorsel.configure(image=tk_resim, width=0)

    def _tabloyu_doldur(self):
        self.tablo.delete(*self.tablo.get_children())
        self.uyari.pack_forget()
        if self.koli is None:
            self._genel_yaz("hasarsiz", "KOLİ BULUNAMADI", "")
            self.ara_butonu.config(state="disabled")
            return
        k = self.koli
        kaynak = "yedek koli" if k["yedek"] else f"koli güveni {k['koli_guven']:.2f}"
        baslik = HASAR_YOK_YAZISI if k["derece"] == "hasarsiz" else f"Genel derece: {DERECE_YAZILARI[k['derece']]}"
        self._genel_yaz(k["derece"], baslik,
                        f"Kolinin hasar oranı %{k['oran']:.1f}  ({kaynak}, {len(k['hasarlar'])} hasar kutusu)")
        for no, h in enumerate(k["hasarlar"]):
            self.tablo.insert("", "end", iid=str(no), values=(h["tur"], f"{h['guven']:.2f}",
                                                              f"{h.get('oran', 0):.1f}", DERECE_YAZILARI[h.get("derece", "hasarsiz")]))
        # Olası hasarlar: oran hesaplanmaz, derece yerine "olası (elle kontrol)"; iid "o..." ile ayrılır
        for no, h in enumerate(k.get("olasi", [])):
            self.tablo.insert("", "end", iid=f"o{no}", values=(h["tur"], f"{h['guven']:.2f}", "—", OLASI_DERECE_YAZISI),
                              tags=("olasi",))
        if k.get("olasi"):
            self.uyari.pack(side="top", fill="x", pady=(4, 0), after=self.genel)
        if k["hasarlar"]:
            self.tablo.selection_set("0")
            self.ara_butonu.config(state="normal")
        else:
            self.ara_butonu.config(state="disabled")

    def _genel_yaz(self, derece_adi, yazi, alt_yazi):
        self.genel.config(text=yazi, bg=DERECE_RENKLERI[derece_adi])
        self.genel_alt.config(text=alt_yazi)

    def ara_adimlari_goster(self):
        # Ne yapar: Seçili hasar kutusunun ara adımlarını (V -> Gauss -> fark -> eşik -> morfoloji) yan yana açar.
        if not self.koli or not self.koli["hasarlar"]:
            messagebox.showinfo("Ara adımlar", "Önce hasarlı bir koli içeren fotoğraf seçin.")
            return
        secili = self.tablo.selection()
        if secili and secili[0].startswith("o"):
            messagebox.showinfo("Ara adımlar", "Olası hasar derece hesabına katılmadığı için ara adımı yoktur.\n"
                                               "Kesin (eşiği geçen) bir hasar satırı seçin.")
            return
        no = int(secili[0]) if secili else 0
        a = tahmin_akisi.ara_adimlar(self.resim_yolu, self.koli, no)

        # Fark yalnızca GÖSTERİM için 0–255'e yayılır (değerler küçük, aksi halde simsiyah görünür)
        fark_gosterim = cv2.normalize(a["fark"], None, 0, 255, cv2.NORM_MINMAX)
        # Üçüncü öğe: panelin altındaki açıklama (yalnızca ikili maskelerde renk anlamı yazılır)
        maske_notu = MASKE_ACIKLAMASI.replace("T", f"{a['esik']:.0f}")
        paneller = [
            (a["renkli"], f"1) {a['tur']} kutusu", ""),
            (a["v"], "2) HSV - V kanalı", ""),
            (a["gauss"], "3) Gauss (5x5) sonrası V", ""),
            (fark_gosterim, f"4) |V - V_ref|, V_ref = {a['v_ref']:.0f}", ""),
            ((a["ham"] * 255).astype(np.uint8), f"5) eşik: fark > {a['esik']:.0f}", maske_notu),
            ((a["temiz"] * 255).astype(np.uint8), "6) açma + kapama", maske_notu),
        ]
        pencere = tk.Toplevel(self.kok)
        pencere.title(f"Ara adımlar — {no + 1}. hasar ({a['tur']})")
        pencere.tk_resimleri = []
        for sira, (goruntu, baslik, not_yazisi) in enumerate(paneller):
            kare = ttk.Frame(pencere, padding=4)
            kare.grid(row=0, column=sira, sticky="n")
            ttk.Label(kare, text=baslik).pack(side="top")
            genislik = max(int(goruntu.shape[1] * ARA_PANEL_YUKSEKLIGI / goruntu.shape[0]), ARA_PANEL_EN_AZ_GENISLIK)
            tk_resim = bgr_den_tk(goruntu, genislik, ARA_PANEL_YUKSEKLIGI)
            pencere.tk_resimleri.append(tk_resim)
            ttk.Label(kare, image=tk_resim, relief="solid").pack(side="top")
            if not_yazisi:
                ttk.Label(kare, text=not_yazisi, foreground="#555", wraplength=genislik).pack(side="top")
        oran = self.koli["hasarlar"][no].get("oran", 0)
        ttk.Label(pencere, padding=6, text=f"Bu kutunun maskesi / koli alanı = %{oran:.1f}   "
                                           f"(kutu kenarlardan %{tahmin_akisi.KUTU_KUCULTME * 100:.0f} küçültüldü)"
                  ).grid(row=1, column=0, columnspan=len(paneller), sticky="w")
        return pencere


def yuksek_dpi_ayarla():
    # Ne yapar: Windows'ta ekran ölçekleme (%125, %150) varken yazı ve görsellerin bulanık olmasını önler.
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass                                              # Windows değilse gerek yok


def main():
    yuksek_dpi_ayarla()
    kok = tk.Tk()
    HasarArayuzu(kok)
    kok.mainloop()                                        # olay döngüsü: pencere kapanana kadar olayları bekler


if __name__ == "__main__":
    main()
