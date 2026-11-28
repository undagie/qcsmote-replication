# Replikasi Eksperimen QC-SMOTE

Repositori ini berisi replikasi eksperimen QC-SMOTE dari makalah P. Upman dan S. N. Gowda, "QC-SMOTE: Quality-controlled SMOTE for imbalanced classification", *Neurocomputing* 711 (2027) 135492, terbit daring 29 Oktober 2026 ([doi:10.1016/j.neucom.2026.135492](https://doi.org/10.1016/j.neucom.2026.135492)). Saya mengerjakan replikasi ini untuk membantu eksperimen disertasi rekan saya yang memakai QC-SMOTE sebagai pembanding utama. Kode, angka hasil, dan log setiap eksperimen disimpan di sini agar setiap angka dalam laporan dapat ditelusuri dan dijalankan ulang.

## 1. Ringkasan temuan

Kode resmi penulis menghasilkan angka QC-SMOTE yang sama dengan berkas hasil yang disimpan penulis di repositorinya. Dengan skrip evaluasi resmi yang tidak diubah, rata-rata AUC di 30 *dataset* adalah 0,9309 dan rata-rata Macro F1 0,8441, sedangkan berkas hasil penulis memberi 0,9309 dan 0,8437. Dua kali jalan memberi angka yang sama persis. Selisih per *dataset* paling besar 0,0043 untuk AUC dan 0,0097 untuk Macro F1, dan diagnosis menunjukkan bahwa sumbernya kemungkinan besar versi CatBoost, bukan QC-SMOTE.

Sebagian besar eksperimen tambahan di versi terbit juga terulang. Hasil QC-SMOTE per tingkat ketimpangan (Tabel 3) berselisih paling besar 0,003 dari paper. Fraksi sampel duplikat yang dihasilkan QC-SMOTE sama dengan paper, dengan selisih paling besar 0,0001. Angkanya 0,4738 di tujuh *dataset* berketimpangan tinggi (Tabel 6) serta 0,0006, 0,2120, dan 0,6207 per tingkat ketimpangan (Tabel 7), sedangkan paper mencatat 0,2121 untuk tingkat sedang. Angka QC-SMOTE dengan empat pengklasifikasi lain (Tabel 11) berselisih paling besar 0,0005.

Angka pembanding di paper tidak dapat dicapai dengan protokol yang menghasilkan angka QC-SMOTE. Delapan pembanding di Tabel 2 disalin dari makalah VS-SMOTE (Qiu dkk., 2025), bukan dijalankan ulang oleh penulis. Ketika pembanding yang implementasinya tersedia dijalankan dengan skrip, pembagian data, dan CatBoost yang sama, AUC semuanya berada di kisaran 0,925–0,931, termasuk tanpa *oversampling* (0,9304). AUC tiga pembanding yang menurut paper dijalankan penulis sendiri, yaitu SMOTETomek, SMOBD, dan Assembled-SMOTE, juga tercetak 0,036–0,044 lebih rendah daripada hasil protokol yang sama. Dalam perbandingan yang setara itu, QC-SMOTE masih unggul signifikan untuk AUC atas SMOTE, SMOTETomek, Assembled-SMOTE, dan SMOTEWB (uji Wilcoxon dengan koreksi Holm, p ≤ 0,014), tetapi tidak unggul signifikan untuk Macro F1 atas pembanding mana pun.

Dua eksperimen tidak terulang dengan kode resmi. Pada uji ablasi (Tabel 4), paper melaporkan Macro F1 turun 0,04–0,05 ketika satu komponen QC-SMOTE dihapus, sedangkan dalam replikasi perubahannya paling besar 0,0015. Pada uji sensitivitas (Tabel 5), paper melaporkan AUC turun sampai 0,8951 untuk ambang *purity* 0,9 dan 0,9105 untuk K = 1, sedangkan dalam replikasi AUC tetap di 0,9301–0,9314 untuk semua nilai yang diuji. Paper tidak menyertakan kode untuk kedua tabel itu. Untuk data multi-kelas (Tabel 9), QC-SMOTE memberi Macro F1 0,7611, bukan 0,7878, tetapi angka ini bergantung pada cara satu-lawan-semua (*one-vs-rest*) yang harus saya tafsirkan sendiri karena tidak dijelaskan di paper.

Temuan ini berarti angka pembanding di paper QC-SMOTE tidak dapat dibandingkan langsung dengan angka QC-SMOTE di paper yang sama. Agar perbandingannya adil, QC-SMOTE dan semua pembanding perlu dijalankan dalam protokol dan lingkungan yang sama, seperti di Bagian 2 repositori ini.

## 2. Isi repositori

Repositori ini terdiri atas dua bagian. Bagian 1 menjalankan skrip *benchmark* resmi penulis apa adanya, lalu membandingkan hasilnya dengan berkas hasil penulis dan angka paper versi arXiv. Bagian 2 memakai kode, data, dan protokol yang sama untuk mengulang eksperimen versi terbit (Tabel 2–12). Kode, komentar, nama berkas, dan keluaran program ditulis dalam bahasa Inggris, sedangkan penjelasan untuk pembaca ada di dokumen ini.

```
qcsmote-replication/
├── README.md                          dokumen ini
├── LICENSE                            lisensi MIT
├── replication-benchmark/             Bagian 1: skrip resmi penulis tanpa perubahan
│   ├── README.md                      rincian teknis
│   ├── replication_qcsmote.ipynb      versi notebook yang berdiri sendiri
│   ├── config/                        commit, alamat unduhan, checksum, angka arXiv v1
│   ├── scripts/                       01_prepare, 02_run, 03_compare, 04_catboost_diagnosis
│   ├── requirements-lock.txt          versi paket Python
│   └── results/                       hasil, log, dan ringkasan
└── replication-published/             Bagian 2: eksperimen versi terbit
    ├── README.md                      rincian teknis dan tafsiran setiap eksperimen
    ├── *.py                           skrip eksperimen
    ├── config/published_numbers.json  angka tabel versi terbit
    └── results/                       CSV per eksperimen, log, dan SUMMARY.md
```

## 3. Bagian 1: kode resmi tanpa perubahan

Semua bahan dikunci agar hasilnya dapat disamakan di komputer lain. Kode QC-SMOTE diambil pada *commit* `7fdece8` (23 Juli 2026), dan 19 berkasnya dicek dengan hash blob git. Sebanyak 29 *dataset* KEEL diunduh dari repositori resmi KEEL dan dicek dengan SHA-256, sedangkan Pima diambil dari OpenML (`data_id=37`) seperti di kode resmi. Versi paket Python dicatat di `requirements-lock.txt`.

Protokolnya mengikuti skrip resmi `benchmark/run_catboost_paper_metrics.py`. Data dibagi dengan validasi silang berstrata lima lipatan yang diulang lima kali (`random_state=42`). StandardScaler dan QC-SMOTE (`k_neighbors=5`, `K_bok=3`) hanya dipasang pada data latih setiap lipatan. Pengklasifikasinya CatBoost dengan 200 iterasi, laju belajar 0,1, dan kedalaman 6. Metriknya AUC-ROC, Macro F1, dan G-Mean, yang dirata-ratakan per *dataset*.

| Besaran | Paper arXiv v1 | Paper versi terbit | Berkas hasil penulis | Replikasi |
|---|---|---|---|---|
| AUC rata-rata QC-SMOTE | 0,9321 | 0,9321 | 0,9309 | 0,9309 |
| Macro F1 rata-rata QC-SMOTE | 0,8408 | 0,8437 | 0,8437 | 0,8441 |
| p Macro F1 QC-SMOTE terhadap VS-SMOTE | 0,127 | 0,127 | 0,1274 | 0,0896 |
| Waktu QC-SMOTE relatif terhadap SMOTE | 39,47× | 39,47× | 39,47× | 39,2–47,0× (lima kali jalan) |

Angka AUC 0,9321 di Tabel 2 paper tidak konsisten dengan paper itu sendiri. Rata-rata Tabel 3 yang ditimbang dengan jumlah *dataset* per tingkat ketimpangan adalah 0,9309, sama dengan berkas hasil penulis dan hasil replikasi. Macro F1 di Tabel 2 sudah dikoreksi pada versi terbit dari 0,8408 menjadi 0,8437, sehingga kini sesuai dengan berkas hasil penulis.

Selisih per *dataset* kemungkinan besar berasal dari CatBoost, bukan dari QC-SMOTE. Di empat *dataset* (yeast5, yeast-2_vs_8, yeast-1-2-8-9_vs_7, dan yeast-1-4-5-8_vs_7), kode QC-SMOTE hanya menduplikasi data minoritas di semua 25 lipatan, dan duplikasi itu memakai pembangkit bilangan acak lama milik numpy (`numpy.random`) yang urutannya dijamin sama antarversi. Data latih di keempat *dataset* itu pasti identik, tetapi hasilnya tetap sedikit berbeda dari berkas penulis. Jumlah *thread* CatBoost juga tidak mengubah hasil. Penulis hanya menulis `catboost>=1.0` di `requirements.txt`, jadi hasil yang identik per *dataset* baru dapat dicapai bila versi CatBoost mereka diketahui.

![Selisih hasil replikasi terhadap berkas hasil penulis per dataset](replication-benchmark/results/per_dataset_difference.png)

Rasio waktu proses berubah dari satu jalan ke jalan berikutnya walaupun mesinnya sama. Dalam lima kali jalan, rasio QC-SMOTE terhadap SMOTE berkisar 39,2–47,0×, dekat dengan angka paper (39,47×). Rasio K-SMOTE dan VS-SMOTE tidak terulang, yaitu 34–42× dan 587–738×, sedangkan paper mencatat 9,84× dan 208,73×. VS-SMOTE di skrip waktu resmi juga bukan implementasi aslinya, melainkan versi ringan yang ditulis penulis khusus untuk pengukuran waktu. Karena itu, klaim waktu proses yang aman dipakai hanya rasio QC-SMOTE terhadap SMOTE, dalam bentuk rentang.

Ringkasan lengkap Bagian 1 ada di [`replication-benchmark/results/SUMMARY.md`](replication-benchmark/results/SUMMARY.md). Angka per *dataset* ada di `comparison_per_dataset.csv`, dan perbandingan setiap sel tabel paper ada di `comparison_tables.csv`.

## 4. Bagian 2: eksperimen versi terbit

Bagian 2 memakai protokol yang sama dengan Bagian 1. Untuk QC-SMOTE, kelas `QCSmote` resmi dipakai tanpa perubahan, dan hasilnya identik dengan Bagian 1 (selisih 0). SMOTE, Borderline-SMOTE-1, SVM-SMOTE, SMOTETomek, dan K-SMOTE diambil dari imbalanced-learn 0.14.1, sedangkan SMOBD, Assembled-SMOTE, SMOTEWB, ProWSyn, dan SMOTE-IPF diambil dari smote-variants 1.0.1. Penulis tidak menyertakan kode untuk Tabel 4–11, jadi varian ablasi, sensitivitas, dan multi-kelas disusun dari uraian paper. Semua tafsiran itu dijelaskan di [`replication-published/README.md`](replication-published/README.md). Varian QC-SMOTE dengan semua sakelar dimatikan memberi hasil yang sama persis dengan kelas resmi di 90 lipatan uji.

| Tabel versi terbit | Isi | Hasil replikasi |
|---|---|---|
| 2 | Perbandingan utama | Angka QC-SMOTE terulang. Pembanding berbeda jauh dari paper (lihat tabel berikutnya). |
| 3 | QC-SMOTE per tingkat ketimpangan | Terulang, selisih paling besar 0,003. |
| 4 | Ablasi pada tujuh *dataset* berketimpangan tinggi | Tidak terulang. Perubahan paling besar 0,0015, sedangkan paper 0,04–0,05. Empat dari tujuh *dataset* selalu ditangani dengan duplikasi saja, jadi komponen yang dihapus hanya dapat memengaruhi tiga *dataset*. |
| 5 | Sensitivitas k, K, *overshoot*, dan ambang *purity* | Tidak terulang. AUC tetap 0,9301–0,9314, sedangkan paper turun sampai 0,8951. |
| 6 | Keragaman sampel sintetis | Terulang untuk QC-SMOTE, QC-SMOTE tanpa duplikasi, SMOTE, dan SVM-SMOTE. Angka ProWSyn, SMOTE-IPF, dan K-SMOTE sebagian berbeda. *Support coverage* tidak dihitung karena rumusnya tidak diberikan. |
| 7 | Fraksi duplikat dan QC-SMOTE tanpa duplikasi | Terulang, selisih paling besar 0,002. |
| 8 | Uji Holm QC-SMOTE terhadap pembanding | Kesimpulannya terulang bila memakai angka pembanding dari paper (p Macro F1 terhadap VS-SMOTE 0,0896; paper 0,127). Dengan pembanding yang dijalankan pada protokol yang sama, kesimpulannya berubah (lihat Ringkasan temuan). |
| 9 | Data multi-kelas (enam *dataset* OpenML) | Tanpa *oversampling* dan SMOTE terulang (0,7629 dan 0,7650; paper 0,7654 dan 0,7657). QC-SMOTE 0,7611, sedangkan paper 0,7878. |
| 10 | Data berdimensi tinggi | Tidak dapat direplikasi karena kelima *dataset*-nya tidak disebutkan. |
| 11 | Pengklasifikasi lain | Kolom QC-SMOTE terulang. Kolom tanpa *oversampling* dan SMOTE 0,04–0,10 lebih tinggi daripada paper. |
| 12 | Waktu proses | Rasio QC-SMOTE 48× SMOTE (paper 39,47×). Waktu bergantung pada mesin. |

Tabel berikut membandingkan Tabel 2 versi terbit dengan hasil protokol yang sama. Kolom sumber menunjukkan asal angka paper. Angka CatBoost dengan SMOTE di Tabel 11 paper (0,7579) juga sama persis dengan angka SMOTE salinan dari Qiu dkk. di Tabel 2, sehingga angka itu kemungkinan bukan hasil menjalankan CatBoost.

| Metode | AUC replikasi | AUC paper | Macro F1 replikasi | Macro F1 paper | Sumber angka paper |
|---|---|---|---|---|---|
| QC-SMOTE | 0,9309 | 0,9321 | 0,8441 | 0,8437 | dijalankan penulis |
| Tanpa *oversampling* | 0,9304 | – | 0,8388 | 0,7378 (Tabel 11) | dijalankan penulis |
| SMOTE | 0,9254 | 0,8731 | 0,8403 | 0,7579 | salinan Qiu dkk. |
| Borderline-SMOTE-1 | 0,9280 | 0,8807 | 0,8399 | 0,7792 | salinan Qiu dkk. |
| K-SMOTE | 0,9282 | 0,8798 | 0,8442 | 0,7936 | salinan Qiu dkk. |
| SMOTEWB | 0,9288 | 0,8689 | 0,8449 | 0,7692 | salinan Qiu dkk. |
| SMOTETomek | 0,9254 | 0,8884 | 0,8400 | 0,7874 | dijalankan penulis |
| SMOBD | 0,9291 | 0,8856 | 0,8404 | 0,7879 | dijalankan penulis |
| Assembled-SMOTE | 0,9264 | 0,8904 | 0,8398 | 0,7952 | dijalankan penulis |

Beberapa bagian versi terbit tidak dapat dijalankan di sini. Implementasi standar VS-SMOTE, RSMOTE, SMOTE-CD, dan SMOTE-WE belum tersedia. CopulaGAN memerlukan paket SDV yang tidak saya pasang, dan NRGBoost tidak tersedia untuk Windows. Tanpa *oversampling*, RUSBoost tidak dapat dilatih di 14 dari 750 lipatan. Di lipatan itu, pohon keputusan pertamanya lebih buruk daripada tebakan acak, dan imbalanced-learn menghentikan pelatihan. Lipatan tersebut dikeluarkan dari rata-rata dan jumlahnya dicatat di kolom `classifier_failures`.

Ringkasan lengkap Bagian 2, termasuk hasil uji Holm, ada di [`replication-published/results/SUMMARY.md`](replication-published/results/SUMMARY.md).

## 5. Cara menjalankan ulang

Replikasi ini dijalankan dengan Python 3.11.9 di Windows 11 (16 inti logis). Langkah pertama memerlukan internet untuk mengunduh kode dan data (sekitar 3 MB), dan setiap berkas yang diunduh dicek dengan *checksum*. Perintah di bawah ditulis untuk PowerShell dan dijalankan dari folder `qcsmote-replication`.

Bagian 1 memerlukan sekitar 15 menit untuk dua kali jalan.

```powershell
$env:PYTHONHASHSEED = "0"
cd replication-benchmark
python -m pip install -r requirements-lock.txt
python -P scripts/01_prepare.py
python -P scripts/02_run.py --repeat 2
```

Sebagai gantinya, *notebook* `replication-benchmark/replication_qcsmote.ipynb` dapat dijalankan dari awal sampai akhir dengan hasil yang sama.

Bagian 2 memerlukan Bagian 1 yang sudah disiapkan, karena memakai kode dan data dari `replication-benchmark/vendor`. Antrean eksperimennya memerlukan sekitar 70 menit dengan empat pekerjaan paralel.

```powershell
cd ..\replication-published
python -m pip install --no-deps --target vendor/pylib smote-variants==1.0.1 minisom==2.3.6 metric-learn==0.7.0
python -P test_variants.py
python -P run_all.py --parallel 4 --threads 4
python -P diversity.py
python -P multiclass.py
python -P runtime.py
python -P compare.py
```

Paket tambahan Bagian 2 dipasang ke folder `vendor/pylib`, bukan ke Python global. Bila pip menolak gabungan `--user` dan `--target`, jalankan `$env:PIP_USER = "0"` lebih dahulu.

## 6. Yang tidak disertakan

Kode QC-SMOTE, data KEEL, dan data OpenML tidak disalin ke repositori ini. Skrip `01_prepare.py` mengunduhnya dari sumber asli dan memeriksa setiap berkas terhadap *checksum* di `replication-benchmark/config/sources.json`. Kode QC-SMOTE berlisensi Apache-2.0, dan KEEL meminta sitasi bila datanya dipakai dalam publikasi.

Berkas PDF paper dan teks halamannya juga tidak disertakan karena dilindungi hak cipta. Yang disimpan hanya angka tabel di `replication-published/config/published_numbers.json`. Pekerjaan lain untuk penelitian rekan saya yang belum terbit tidak dimasukkan ke repositori ini.

## 7. Lisensi

Kode, dokumen, dan hasil yang saya buat di repositori ini berlisensi MIT, seperti tertulis di berkas [`LICENSE`](LICENSE). Lisensi itu tidak berlaku untuk dua bagian milik penulis QC-SMOTE. Bagian pertama adalah salinan berkas hasil penulis di `replication-benchmark/results/authors_repo/`, dan bagian kedua adalah potongan kode resmi yang dikutip di `replication-published/qc_variants.py` untuk membuat varian ablasi. Keduanya tetap berlisensi Apache-2.0, dan salinan lisensinya disertakan di `replication-benchmark/results/authors_repo/LICENSE`. Angka tabel di `published_numbers.json` dikutip dari paper untuk keperluan perbandingan.

## 8. Riwayat pekerjaan

| Tanggal | Pekerjaan |
|---|---|
| 27 November 2026 | Skrip resmi dijalankan dua kali dan dibandingkan dengan berkas hasil penulis serta paper versi arXiv (Bagian 1). |
| 28 November 2026 | Angka dicocokkan dengan versi terbit, lalu eksperimen Tabel 2–12 dijalankan (Bagian 2). |
| 28 November 2026 | Kode dan keluaran Bagian 1 diterjemahkan ke bahasa Inggris dan dijalankan ulang, dengan hasil yang sama persis. |

## 9. Rujukan

- P. Upman dan S. N. Gowda. QC-SMOTE: Quality-controlled SMOTE for imbalanced classification. *Neurocomputing* 711 (2027) 135492. https://doi.org/10.1016/j.neucom.2026.135492
- Kode resmi QC-SMOTE: https://github.com/parthupman/QC-SMOTE, *commit* `7fdece814bde7b50bff588075e95b1cc76da85ed`.
- J. Alcalá-Fdez dkk. KEEL Data-Mining Software Tool: Data Set Repository, Integration of Algorithms and Experimental Analysis Framework. *Journal of Multiple-Valued Logic and Soft Computing* 17 (2011) 255–287.
