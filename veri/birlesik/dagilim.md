# Birleşik veri kümesi — sınıf dağılımı

Üretildi: `python src/birlestir.py` (tohum = 42)

## Eğitime hazır (koli etiketi tam)

| Bölüm | Görüntü | koli (görüntü / nesne) | ezik (görüntü / nesne) | yirtik (görüntü / nesne) | islak (görüntü / nesne) |
|---|---|---|---|---|---|
| train | 617 | 615 / 849 | 35 / 37 | 383 / 1075 | 94 / 257 |
| valid | 182 | 182 / 266 | 8 / 8 | 113 / 345 | 33 / 93 |
| test | 95 | 95 / 125 | 5 / 5 | 62 / 160 | 15 / 43 |

## koli_eksik/ (yarı otomatik etiketlenecek)

| Bölüm | Görüntü | koli (görüntü / nesne) | ezik (görüntü / nesne) | yirtik (görüntü / nesne) | islak (görüntü / nesne) |
|---|---|---|---|---|---|
| train | 437 | 0 / 0 | 157 / 187 | 105 / 163 | 79 / 253 |
| valid | 119 | 0 / 0 | 47 / 54 | 23 / 44 | 16 / 74 |
| test | 56 | 0 / 0 | 23 / 25 | 7 / 12 | 10 / 37 |

## Temizlik özeti

- atilan_sinif: 830
- ayiklanan_kopya: 100
- bozuk_cokgen: 1
- egitime_hazir_goruntu: 894
- koli_eksik_goruntu: 612
- okunan_goruntu: 1606
