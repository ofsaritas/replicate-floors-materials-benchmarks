# Ek C (final05/analiz05 goruldukten SONRA, asagidaki deneyler kosulmadan ONCE, 2026-11-25; Q1 surumu)

Kullanici talebi: "Evet, 05 ile devam"; "profesyonel Q1 seviyede, konferans seklinde degil, tum deneyler".

## Konum (tam metin okunan kaynaklar)
- Li 2021 (arXiv 1912.08141 tam metin): tekrarlardan R2 ust siniri, ortalama gurultu varyansi ile; enzim Topt icin coklu olcumden (7.84 C)^2 ve tavan 0.77. "Tekrardan tavan" fikri YENI DEGIL.
- Hamidieh 2018 (tam metin): tekrar eden SATIRLAR silinmis; gercek tekrar mi kayit tekrari mi bilinemez demis. Hata 25 kez 2/3-1/3 rastgele bolme.
- Sizochenko 2020 (PMC tam metin, sonu kesik): tekrarlar ayiklanmis, SD>5 K (Tc>10) / >2 K (Tc<10) atilmis.
- Trezza ve Chiavazzo 2023 (arXiv 2311.09891v1): Stanev kurali (SD<=5 K ise ortalama, degilse hepsi atilir), goreli SD onerisi, gizli degisken.
- Lee 2025 (MLST): cok olcumlu bilesimlere ortalama; "inherent noise". Manium 2026: medyan, yayilim kaydi.
- Katki alani: satir agirlikli heterojen taban, varsayimsiz alt sinir D, ogrenici hatasindaki pay, kurasyon kazancinin ayristirilmasi, esli test.

## Taslak duzeltmesi
"0.1 K fark tabana gore kucuk" cumlesi mantik hatasi: ortak taban esli farki engellemez. Yerine eslestirilmis grup-bootstrap.

## Nicelikler
- F = sum n s^2 / sum n : gorulmemis yeni rapor icin beklenen kayip (kusursuz grup-ortalamasi kestiricisi).
- D = sum SS_g / sum n_g : tekrarli satirlarda HER bilesim-fonksiyonu icin deterministik alt sinir (dagilim varsayimi yok). Silinmis birebir tekrar senaryosunun limiti.

## Deneyler
- E1 Esit butceli ayar: LightGBM, XGBoost, CatBoost, RF, ET, MLP; dis 5-kat grup CV, tohum 20-22; ic 3-kat grup CV; Optuna TPE 20 deneme (ilki varsayilan), amac ic RMSE. H6: ayar, pay degerini 0.05'ten fazla degistirmez.
- E2 Temsil: 81 ozellik / element kesirleri / ikisi (LGBM, ET, MLP) ve Ridge, kNN. H11: pay temsile gore 0.05'ten az oynar.
- E3 Simulasyon: F, havuz varyansi, medyan, D yanliligi; grup-bootstrap kapsamasi (homo, hetero, agir kuyruk, n-sigma iliskili).
- E4 Duyarlilik: silinmis tekrar senaryosu r=1,2,5,inf; en uc satiri cikarma (n>=3).
- E5 Kurasyon: egitim kurali {satir, grup ort., medyan, SD>5 at+ort, Sizochenko esikleri at+ort, RSD>20% at+ort} x degerlendirme {tum satir, grup ort., kuraldan gecen grup}. H7: gorunen kazancin cogu test kolaylasmasidir; ham testteki kazanc <1%.
- E6 Gurultu: egitim etiketine N(0, kappa^2 v_hat(x)), kappa 0, .5, 1, 2; MSE, grup MSE, MAE, Huber5, RCN-tahmin, RCN-kahin. H8: RCN kazanci kappa ile artar, kappa>=1'de MSE'yi gecer.
- E7 Ogrenme egrisi: egitim gruplarinin %10-100'u; MSE_rep - F'nin N ile azalisi (LGBM, ET, MLP).
- E8 Istatistik: OOF ustunde esli grup-bootstrap RMSE farki, Holm; kat bazli Nadeau-Bengio duzeltmeli t (25 kat). H9: en iyi uc ogrenici ayirt edilemez.
- E10 Aralik: tohum 30-39, nominal 80/90/95; aile bazli kapsama; ayni 5 yontem (yeni yontem eklenmez).
- E11 Aile disi (leave-family-out). H10: pay < 0.3.
- E13 Yakin-tekrar yarivariogrami (tekrar disi satirlar icin ust sinir niteliginde nugget).
- E14 Yayilimin tanimlayicilari: n, Tc, oksijen tamsayiligi, aile, eleman sayisi; en buyuk katkili 10 bilesim.

Kural: hicbiri sonuc gorulduktan sonra yeniden ayarlanmaz; basarisiz hipotez negatif yazilir. Tek veri seti.
