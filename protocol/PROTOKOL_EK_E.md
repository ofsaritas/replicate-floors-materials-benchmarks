# Ek E: SuperCon2 cikarim hatasi kontrolleri (E18-E19)
Yazildi: 2026-11-26, E16-E17 sonuclari goruldukten SONRA, E18-E19 hicbir sonucu hesaplanmadan ONCE.
Karar sonuclardan once verildi: E18 ve E19 kosulur ve sonuc ne olursa olsun makalede raporlanir. Ornek denetim (kayitlarin kaynak makaleyle elle karsilastirilmasi) maliyet nedeniyle yapilmayacak.

## E18 iki veri karsilastirmasi
UCI bilesimleri `unique_m.csv` element miktarlarindan kesirlere, 3 ondalik (SuperCon2 ile ayni anahtar).
Ortak bilesim: iki veride de en az iki satiri olan bilesim.
Ortak bilesimlerde havuzlanmis grup ici varyans V = SS_ic / (N - G), ayri ayri UCI ve SuperCon2 icin. Fark V_SC2 - V_UCI ve oran.
Aralik: ortak bilesimler uzerinde 2000 grup bootstrap (ayni bilesim kumesi iki veride birlikte ornelenir).
Yorum: UCI elle derlenmis kaynaktan gelir, metin madenciligi hatasi tasimaz; UCI'da ozdes raporlar silindigi icin yayilimi yuksege yanlidir. Fark, SuperCon2'deki ek (buyuk olasilikla cikarim) varyansinin yaklasik, alt yonde muhafazakar bir tahminidir.
Ayrica: SuperCon2 kayitlarinin, ayni bilesimin UCI degerleri araliginin [min - 5 K, max + 5 K] icinde kalan orani.
H15: ortak bilesimlerde V_SC2 > V_UCI (bootstrap araliginin alt siniri > 0).

## E19 aykiri deger duyarliligi
Kural (onceden sabit): SuperCon2 tekrarli bilesimlerinde, bilesim medyanindan sapma |Tc - medyan| > 5 * max(1.4826 * MAD, 1 K) olan kayitlar cikarilir. Cikan oran raporlanir.
Kalan veride: F, D; E17 (LightGBM, ExtraTrees, ayni ayar, tohum 0-4) paylari; E16 basinc ve numune bicimi (500 permutasyon).
Bu bir duyarlilik analizidir, ana sonuc degildir; sonuca gore filtreleme oldugu icin yalnizca "bulgu bu kayitlara bagli mi" sorusunu yanitlar.
H16: kural sonrasi F payi en az 0.5 kalir.
H17: kural sonrasi basinc sinifi azalmasi permutasyon %99 degerinin ustunde kalir.
