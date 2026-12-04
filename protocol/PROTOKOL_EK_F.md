# Ek F: dagilim tahmini (E20)
Yazildi: 2026-11-26, E1-E19 goruldukten SONRA, E20 hicbir sonucu hesaplanmadan ONCE. Mimari ve ayarlar burada sabitlenir; test sonucuna gore degistirilmez.
Amac: ayni bilesimin birden cok Tc'ye sahip olmasi, tek nokta tahmin yerine kosullu dagilim tahminiyle modellenir. Tekrarli bilesimler, dagilim tahmininin gercek coklu degerlere karsi degerlendirilmesini saglar.

## Veri ve bolme
UCI 464, 81 tanimlayici, gruplar ortak05 ile ayni. Bilesim-gruplu 5 kat, YENI tohumlar 50-54 (daha once hicbir deneyde kullanilmadi).

## Yontemler (her kat icinde yalnizca egitim satirlari kullanilir)
- M1 Gauss sabit: LightGBM ortalama (sabit ayar); sigma = egitim icinde 3-kat grup OOF artiklarinin RMS'i.
- M2 Gauss degisen: ayni ortalama; sigma(x)^2 = c * exp(g(x)), g = LightGBM (sabit ayar, 300 agac) log(r^2 + 1) uzerine, r ic OOF artik; c, OOF'ta ortalama r^2'yi eslestirir.
- M3 Kantil LightGBM: 19 kantil (0.05, 0.10, ..., 0.95), objective=quantile, sabit ayar; kesisen kantiller siralanir.
- M4 Karisim agi (MDN): 81 standart girdi, 3 gizli katman x 256, ReLU, dropout 0.1, K=3 Gauss bileseni, hedef standartlastirilmis, AdamW lr 1e-3 wd 1e-4, 150 donem, yigin 512, sigma alt siniri 0.5 K, tum egitim satirlarinda negatif log-olabilirlik.
- M5 (onerilen) LightGBM + artik karisimi: ortalama M1'deki LightGBM; artiklarin kosullu dagilimi M4 ile ayni mimariyle ic 3-kat OOF artiklari uzerinde ogrenilir; tahmin dagilimi = LightGBM ortalamasi + artik karisimi.

## Olcutler (test katinda)
- Ana: 19 kantilde ortalama pinball kaybinin iki kati (QS19, CRPS yaklasimi). Butun yontemler ayni 19 kantilde degerlendirilir. Satir turune gore: tum, tekrarli, tekil.
- Ikincil: %80 ve %90 merkezi aralik kapsamasi; M1, M2, M4, M5 icin ortalama NLL; nokta RMSE (dagilim ortalamasi); s_g > 10 K olan tekrarli test gruplarinda %90 araliga dusen satir orani.

## Hipotezler
- H18: M5, tekrarli satirlarda QS19'da M2'den 5 tohumun en az 4'unde daha iyi.
- H19: M5, tum satirlarda QS19'da M2'den 5 tohumun en az 4'unde daha iyi.
- H20: M5, tekrarli satirlarda QS19'da M3'ten 5 tohumun en az 4'unde daha iyi.
- M4 bir ablasyondur (guclu nokta modeli olmadan karisim). Yon iddiasi yok.
Sonuc ne olursa makalede raporlanir. Olumsuz cikarsa yontem katkisi iddia edilmez.
