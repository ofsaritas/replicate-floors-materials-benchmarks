# Veri bildirimi (SHA-256), 2026-12-02

| Veri | Dosya | Bayt | SHA-256 | Lisans | Kaynak |
|---|---|---|---|---|---|
| UCI 464 train.csv | `dataset/superconductivity_464/train.csv` | 23859780 | `4dfb6e3a1f6ffd969e5a5e42f093c4800d1e2a6c8b1e309f8fcd9f23d86952f3` | CC BY 4.0 | doi:10.24432/C53P47 |
| UCI 464 unique_m.csv | `dataset/superconductivity_464/unique_m.csv` | 4291603 | `b68ae6b55ea8581eff8b1ffba073a899db7e2d2f7f3b781bb0802f643f51e5f7` | CC BY 4.0 | doi:10.24432/C53P47 |
| SuperCon2 records | `dataset/supercon2/supercon2_v22.12.03.csv` | 14616331 | `13a18935213c570bb06d1f7ba4aa209abe535b37eaae3c8dafa382b4bb8efc52` | CC BY 4.0 | doi:10.48505/nims.3735 |
| SuperCon2 papers | `dataset/supercon2/supercon2_1203_papers.csv` | 2290255 | `efed62229675c77ca514d4fd617d3080dd72f377519e1035f77c9d48d66632bf` | CC BY 4.0 | doi:10.48505/nims.3735 |
| SuperCon2 cleaned (derived) | `results/sc2_temiz.csv` | 1462765 | `ab3719fb4d2c45cb0b27fbdffd0262a91efc81fc7724745dcc377278869afc15` | CC BY 4.0 (derivative) | derived by kod/sc2_hazirla.py |
| Band gap raw (Zhuo) | `dataset/expt_gap_zhuo/expt_gap.json.gz` | 50592 | `2d0980e3533c1ba6ad6e392a88f08cfcf2d311d4b7fe6eb0b0c8e876211dfda3` | MIT | doi:10.6084/m9.figshare.7289687.v1 |
| Band gap Matbench | `dataset/matbench_expt_gap/matbench_expt_gap.json.gz` | 37200 | `783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2` | MIT | doi:10.6084/m9.figshare.9765779.v1 |
| 3DSC MP | `dataset/3dsc_mp/3DSC_MP.csv` | 9457406 | `353b86f9c60505d11a3e25df8312da02ff88fd8e27af05b632dec4739d52eb24` | CC BY 4.0 (README) | github aimat-lab/3DSC, file commit cd71d3a46c (2022-06-20) |

Kod surumleri: NoiseEstimator `faf4fda156d51e368a766517fda40d6bbddb1c77` (MIT, v0.0.2 etiketi yok); 3DSC makale commit'i `2471dd51a298a854cb4f365ebd39e72c7cbf3634`, main `8d69ca9c94b83d387378549225d3b7c3af85ca42` (SuperCon temizleme, esleme ve benzerlik kodu iki surumde ayni, `_6`, `_2_1`, README farkli).
Tohumlar: mevcut deneyler kod icinde (gruplu bolme tohum 0-4, ayar 20-22, gurultu 40-44, aralik 30-39); yeni analizler 20261203.
