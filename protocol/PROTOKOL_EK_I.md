# Ek I: floor_audit ucuncu veri setinde, deneysel bant araligi (E23)
Yazildi: 2026-11-27, E22 sonuclari goruldukten SONRA, E23 icin yalnizca satir/grup sayimi ve grup s.d. ceyrekleri goruldukten sonra, hicbir ogrenici kosulmadan ve D, F, S_D hesaplanmadan ONCE. Kullanici istegi: "B'yi yap" (yontemin genelligi).

## Veri
- Matbench expt_gap (ml.materialsproject.org, 37200 bayt, sha256 dataset/matbench_expt_gap/sha256.txt): 4604 satir, normallestirilmis bilesimde yalnizca 3 tekrarli grup. Tekrarlar yayimdan once birlestirilmis; taban hesaplanamaz. Bu gozlem raporlanir, veri analizde kullanilmaz.
- Ham surum: Zhuo, Mansouri Tehrani, Brgoch 2018 (J. Phys. Chem. Lett. 9, 1668), matminer expt_gap, figshare dosya 13464434 (50592 bayt, sha256 dataset/expt_gap_zhuo/sha256.txt). 6354 satir, sutunlar formula, gap expt (eV).
- Gorulen sayim: 4917 bilesim, 465 tekrarli grup, 1902 tekrarli satir; tekrarli gruplarda s.d. medyani 0.085 eV.

## Temizlik ve gruplama
pymatgen Composition ile kesirsel bilesim; grup = 3 ondalikli element kesri dizgesi (SuperCon2 ile ayni). Ayristirilamayan formul atilir ve sayilir. Deger filtresi yok; sifir bant aralikli (metal) satirlar kalir.

## Ogreniciler ve degerlendirme (E17 ile ayni)
Girdi: element kesirleri. LightGBM ve extra trees ortak05 varsayilan ayarlari (lgb, et), ayrica egitim ortalamasi. GroupKFold(5, shuffle=True, random_state=0-4). Ayar yok. OOF tahminleri results/e23_oof/ altina kaydedilir.

## Olcutler
floor_audit (kod/floor_audit.py, Ek H tanimlari, 2000 grup bootstrap, tohum 7): D, F, sqrt(D), RMSE (tum, tekrarli, tekil), D ve F payi, E, S, S_D, S_F.

## Hipotez
Yok, betimsel. Sonuc ne olursa raporlanir. Not: bilesim ayni olup kristal yapisi farkli (polimorf) kayitlar ayni gruptadir; bu, bilesimden yapilan tahmin icin gercek bir taban kaynagidir ve makalede boyle yazilir.
