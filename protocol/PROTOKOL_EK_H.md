# Ek H: tabana gore duzeltilmis beceri ve floor_audit araci (E22)
Yazildi: 2026-11-27, E1-E21 goruldukten SONRA, E22'nin hicbir sayisi hesaplanmadan ONCE. Kullanici istegi: "yontemimizi gelistir" (oneri A: tabana gore duzeltilmis skor, C: acik kaynak arac).

## Amac
Yeni ogrenici veya yeni egitim yok. Mevcut ayristirmayi (denklem 2, MSE_rep = D + E) bir degerlendirme yontemine cevirmek: her benchmark icin ayni bes sayiyi ureten, tek fonksiyonluk bir arac ve bir beceri olcusu.

## Tanimlar (yalnizca tekrarli satirlar, out-of-fold tahminler)
- D: varsayimsiz sinir (mevcut tanim).
- MSE_m: ogrenici m'nin tekrarli satirlardaki karesel hatasi; E_m = MSE_m - D >= 0 (giderilebilir hata).
- Referans: ayni gruplu katlarda egitim ortalamasi (out-of-fold). MSE_0, E_0 = MSE_0 - D.
- Siradan beceri: S_m = 1 - MSE_m / MSE_0.
- Tabana gore duzeltilmis beceri: S_m^D = 1 - E_m / E_0 = (MSE_0 - MSE_m) / (MSE_0 - D). Bilesimden yapilan herhangi bir tahminin ulasabilecegi kazancin ne kadarinin elde edildigi. Ust siniri 1 (yalniz grup ortalamasini tahmin eden model).
- Ikincil (beklenen kayip) surum: S_m^F = (MSE_0 - MSE_m) / (MSE_0 - F). Varsayim gerektirir, ikincil raporlanir.
- RMSE tavani: sqrt(D).
- Ogreniciler arasi fark E'de MSE'deki ile ayni (D sadelesir). Yontem siralamayi DEGISTIRMEZ; yorumu (kalan pay) degistirir. Bu makalede acikca yazilir.

## Aralik
2000 grup bootstrap (tekrarli gruplar yeniden ornekleme), bes tohum karesel hatada ortalanir, yuzdelik %95. Tohum 7 (yeni).

## Veri setleri
1. UCI 464: final05_oof grouped, 6 dogrusal olmayan ogrenici + ridge; egitim ortalamasi referansi gsplit(seed 0-4) ile hesaplanir.
2. SuperCon2 (sc2_temiz.csv): E17'nin aynisi (LightGBM, ExtraTrees, egitim ortalamasi, GroupKFold(5, shuffle, seed 0-4)) yeniden kosulur ve OOF kaydedilir. Tutarlilik kontrolu: yeniden kosulan RMSE'ler sc2_e17_tohum.csv ile 0.01 K icinde ayni olmali; degilse fark raporlanir.

## Arac
kod/floor_audit.py: floor_audit(y, groups, preds: dict ad -> [OOF dizileri], reference=..., n_boot, seed) -> tablo (D, F, sqrt(D), MSE, E, S, S^D, S^F, araliklar, tekrarli/tekil RMSE). Yalnizca numpy ve pandas. Dogruluk testi: UCI'de E8 sonuclari (D=46.2, share_D) aynen elde edilmeli.

## Hipotez
Yok. Betimsel ek; sayilar ne cikarsa raporlanir. Tanim sonuc gorulduktan sonra degistirilmez.
