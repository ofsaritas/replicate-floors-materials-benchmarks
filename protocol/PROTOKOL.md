# Protokol (kosudan ONCE yazildi, 2026-11-25)
Veri: UCI 464. Grup = 81 ozellik vektoru (4 hane) ayni olan satirlar. Fold: grup bazli 5-kat, tohum 0-4.
H1 Rastgele bolme RMSE'si grup bazlidan dusuktur; fark test satirinin train'de ikizi olanlarda toplanir.
H2 Tekrar ici varyans heteroskedastiktir ve gorulmemis bilesimde tahmin edilebilir (Spearman > 0).
H3 Tekrar kalibrasyonlu agirlik (RCN: w=1/(tau2+v/n)) sabit kayiplardan iyi RMSE/MAE verir.
H4 Robust kayiplar yuksek-Tc (>=77 K) hatasini buyutur; RCN buyutmez.
Negatif kontrol: v(x) train satirlari arasinda karistirilir (RCN-perm); kazanc kayboluyor mu?
Trivial: ortalama, kNN1. Test etiketi hicbir ayarda kullanilmaz. Ana metrik: grup-ortalamasi hedefte RMSE ve MAE; ham satir RMSE'si de verilir.
Sonuc negatifse oyle raporlanir.

# Ek A (pilot05 goruldukten SONRA, pilot05b kosulmadan ONCE, 2026-11-25)
Pilot05 (tohum 0-4): H1 kucuk etki, H2 dogrulandi, H3 DOGRULANMADI (RMSE), H4 yarim. Fair kaybi iraksadi, baseline sayilmaz.
RCN ayni testte yeniden ayarlanmayacak; negatif sonuc makalede kalir. Deneme sayisi: nokta tahmini icin 11 varyant.
H5 (yeni, pilottan turetildi -> kesifsel): tekrar varyansindan ogrenilen sigma(x), conformal araliklari ayni kapsamada daha iyi yapar.
Tohum 10-14 (veri ayni, bolme yeni; bagimsiz veri DEGIL). Ana metrik tek: ham satirda %90 Winkler (interval) skoru.
Rakipler: sabit split-conformal, artik-olcekli, CQR, tekrar-olcekli sqrt(tau2+v), tekrar-olcekli permutasyon (negatif kontrol).
Basari: tekrar-olcekli, artik-olcekliyi ve CQR'yi Winkler'de 5/5 tohumda gecerse. Aksi halde H5 de negatif yazilir.
Ayrica hata ayristirma: tekrarli test bilesimlerinde MSE = saf (tekrar) varyans + model payi.

# Ek B (pilot05b goruldukten sonra, final05 kosulmadan once, 2026-11-25)
H5 NEGATIF: tekrar-olcekli, artik-olcekliye (37.7) ve CQR'ye (43.1) Winkler'de 0/5 yenildi (44.9); sabit ve permutasyonu 5/5 gecti. Kosullu olcu karsiligi yok: yontem iddiasi yok.
Yon: denetim/benchmark. Ana nicelik F = sum_g n_g s_g^2 / sum_g n_g (tekrarli gruplar, satir agirlikli yansiz taban) ve F / MSE.
Oldugu gibi: F, bilesim TEK girdi oldugunda kusursuz modelin bile altina inemeyecegi hatadir; basinc, oksijen, kayit hatasi dahildir, "olcum hatasi" diye adlandirilmaz.
Ogreniciler (sabit ayar, ayarsiz): LightGBM, XGBoost, CatBoost, RandomForest, ExtraTrees; 5 tohum x 5 kat; random ve grup. CI: bilesim-grup bootstrap (1000).
Duyarlilik: gruplama 81 ozellik / malzeme dizgesi / norm. bilesim; s_g>30 K gruplari cikarma; tam tekrar 70 satiri cikarma; aile (kuprat/demir/diger).
