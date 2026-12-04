# Ek D: ikinci veri seti ve kosullu taban (E16-E17)
Yazildi: 2026-11-26, SuperCon2 temizleme sayimlari (results/sc2_sayim.csv) goruldukten SONRA, hicbir taban/hata sonucu hesaplanmadan ONCE.

## Veri
SuperCon2 v22.12.03 (Foppiano ve ark. 2023; NIMS MDR doi 10.48505/nims.3735; CC BY 4.0). arXiv makalelerinden metin madenciligiyle cikarilmis 40324 kayit.
Temizleme kod/sc2_hazirla.py: tek sayili Tc (0-300 K), pymatgen ile cozulen formul (x,y,z degiskenleri `variables` alanindan; herhangi bir oran >20 ise kisaltma sayilip atilir, or. Bi2212), ayni makalede ayni bilesim+Tc tekrarlari tek sayilir.
Sonuc: 13942 satir, 2676 bilesim, 1193 tekrarli bilesim, 12459 tekrarli satir.
Grup: kesirsel bilesim, 3 ondalik. Kosullar: kaynak makale (doi, yoksa baslik), basinc sinifi (ambient/0.1-10/10-100/>100 GPa), numune bicimi (film/tek kristal/polikristal), olcum yontemi (direnc/manyetik/isil), katki etiketi (under/optimal/over/undoped).
Bilinen sinir: metin madenciligi Tc'yi yanlis malzemeye baglayabilir (or. MgB2 icin 160 K kayitlari). Bu hatalar yayilimin parcasidir; ciktiya bakarak SILINMEZ.

## E16 kosullu taban
Her kosul c icin S_c = tekrarli bilesimlerde c'si kayitli satirlar.
V0 = SS_ic(bilesim) / (N - G_bilesim), V1 = SS_ic(bilesim x c) / (N - G_bilesim x c), S_c uzerinde. Azalma R = 1 - V1/V0.
Bos dagilim: c, bilesim gruplari ICINDE 500 kez karistirilir (gruplarin bolunme yapisi korunur). p = (1 + #(R_perm >= R)) / 501.
Ayrica D bicimi (SS/N) raporlanir; bolme D'yi mekanik olarak dusurdugu icin ana olcu V ve permutasyon karsilastirmasidir.
H12: kaynak makaleye kosullamak R'yi bos dagilimin ustune cikarir (p < 0.01).
H13: basinc sinifina kosullamak R'yi bos dagilimin ustune cikarir (p < 0.01).
Numune bicimi, olcum yontemi, katki: kesifsel, yon iddiasi yok.

## E17 ogrenici payi (ikinci veri)
Girdi: element kesirleri (veride gecen tum elementler). LightGBM ve ExtraTrees, UCI'daki sabit ayarlar. Bilesim-gruplu 5 kat, tohum 0-4.
Tekrarli satirlarda MSE = D + kalan ayristirmasi ve F/MSE payi raporlanir.
H14: SuperCon2'de F payi en az 0.5 (UCI'da 0.61-0.68).
Ayar yapilmaz; sonuc ne cikarsa yazilir. UCI sonuclari degistirilmez.
