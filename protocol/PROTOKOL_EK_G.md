# Ek G: degismezlik kisitli CNN, aile disi aktarim (E21)
Yazildi: 2026-11-26, E1-E20 goruldukten SONRA, E21 hicbir sonucu hesaplanmadan ONCE. Kullanici istegi: "causal CNN". Zaman serisi olmadigi icin nedensel (causal) ile kastedilen, ortamlar arasi degismez iliski ogrenimi olarak uygulanir (V-REx, IRMv1).

## Veri
UCI 464, element kesirleri (unique_m.csv) 9x18 periyodik tablo goruntusune yerlestirilir (lantanitler satir 8, aktinitler satir 9). Ortam = aile (cuprate, iron-based, other; ortak05 tanimi).
Tasarim E11 ile ayni mantik: iki aileyle egit, ucuncu ailede test et. Egitim ailesiyle test ailesi arasinda satir paylasimi yok. Tohumlar 60-64 (yeni).

## Model (tum yontemlerde ayni, sabit)
Conv 3x3 32 kanal - ReLU - Conv 3x3 64 - ReLU - duzlestir - 128 - ReLU - dropout 0.1 - 1. Hedef egitim verisinde standartlastirilir. AdamW lr 1e-3 wd 1e-4, 60 donem, yigin 256, her yigin iki ortamdan dengeli (ortam basina 128).
- ERM: iki ortamin ortalama MSE'si.
- V-REx (Krueger ve ark. 2021): ortalama MSE + 10 x ortam risklerinin varyansi, ceza ilk 10 donemden sonra.
- IRMv1 (Arjovsky ve ark. 2019): ortalama MSE + 100 x ortam basina kukla olcek gradyaninin karesi, ceza ilk 10 donemden sonra.
Ayar yapilmaz.

## Olcut
Test ailesinde RMSE (K) ve egitim ortalamasina gore oran. Ayrica egitim ailelerinde 5-kat gruplu degil, yalnizca test ailesi raporlanir.

## Hipotezler
- H21: V-REx, ERM'den test ailesi RMSE'sinde 3 ailenin en az 2'sinde, 5 tohumun en az 4'unde daha iyi.
- H22: IRMv1 icin ayni.
Sonuc ne olursa raporlanir.
