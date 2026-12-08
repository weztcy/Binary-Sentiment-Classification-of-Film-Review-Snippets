# Laporan Akhir: Binary Sentiment Classification of Film Review Snippets (SST-2)

## 1. Ringkasan Hasil

Proyek ini membangun sistem klasifikasi sentimen biner berbahasa Inggris (`negative` = `0`, `positive` = `1`) untuk cuplikan ulasan film menggunakan dataset lokal **Stanford Sentiment Treebank v2 (`stanfordnlp/sst2`)**. Seluruh pipeline dijalankan secara deterministik dengan `seed = 42` (`split_list_id = 9f827c9ed412cabc`) dari root proyek tanpa memodifikasi direktori sumber `dataset/`.

- **Model terpilih:** `tfidf_word_char_linearsvc_c1.0` (gabungan Word TF-IDF `(1, 2)` dengan tokenisasi yang menjaga negasi dan tanda baca `!`/`?`, serta Character-wb TF-IDF `(3, 5)`, diikuti `LinearSVC(C=1.0)` dengan skor bertipe `margin` pada ambang `0.0`).
- **Metrik utama aktual pada evaluasi akhir berlabel (`final_labeled`, `validation` resmi, $n = 872$):**
  - **Selected Model (`tfidf_word_char_linearsvc_c1.0`):** `macro-F1 = 0.8265`, `accuracy = 0.8268` (`negative F1 = 0.8187`, `positive F1 = 0.8342`).
  - **Baseline (`majority_baseline`, kelas mayoritas `positive`):** `macro-F1 = 0.3374`, `accuracy = 0.5092`.
  - **Selisih terhadap baseline:** `+0.4891` macro-F1 dan `+0.3176` accuracy.
- **Metrik pada split pemilihan model (`tune`, $n = 6.698$):** `macro-F1 = 0.9323`, `accuracy = 0.9331` (baseline `0.3579`).
- **Prediksi test resmi (`predict_only`, $n = 1.821$):** menghasilkan `1.821` prediksi tersimpan di [outputs/predictions/official_test.jsonl](outputs/predictions/official_test.jsonl) (`863` `negative` [47.39%] dan `958` `positive` [52.61%]). Karena seluruh label pada `test` bernilai `-1`, tidak ada metrik berlabel yang dihitung dari split `test`.
- **Temuan terpenting:** Terdapat selisih `0.1058` poin macro-F1 antara `tune` (`0.9323`) dan `final_labeled` (`0.8265`). Audit panjang cuplikan dan evaluasi berbasis kelompok panjang mengonfirmasi bahwa pergeseran ini sangat dipengaruhi oleh *length shift*: `train`/`tune` didominasi fragmen pendek ber-median **7 kata**, sedangkan `validation` resmi (`final_labeled`) terdiri atas kalimat penuh ber-median **19 kata** (633 dari 872 contoh validasi berada pada kuartil terpanjang `14+ words (Q4)`, di mana macro-F1 turun menjadi `0.8142` dibandingkan `0.9156` pada rentang `4-7 words (Q2)`).

---

## 2. Data dan Pembagian

### 2.1 Kontrak dan Skema Dataset
- **Sumber & Revisi:** `stanfordnlp/sst2` (konfigurasi manifest `null`, metadata split `default`, folder `01_sentiment`, revisi `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb`, diunduh `2026-12-04T01:57:57.933997+00:00`).
- **Kolom & Tipe:** `idx` (`int32`), `sentence` (`string`), `label` (`ClassLabel`: `0 = negative`, `1 = positive`; nilai `-1` pada `test` menandakan data tidak berlabel).
- **ID stabil:** Setiap baris direkam dengan `source_split`, `row_index`, dan `example_id` (`idx` bawaan) di [outputs/splits/assignments.jsonl](outputs/splits/assignments.jsonl).

### 2.2 Audit Data Awal dan Penyaringan
Audit lengkap tersimpan di [outputs/data_audit.json](outputs/data_audit.json). Kunci audit dibentuk menggunakan normalisasi Unicode **NFKC**, pelipatan huruf besar/kecil (**`casefold()`**), dan perapian spasi ganda.

| Tahap / Split / Peran | Jumlah Baris | `negative` (0) | `positive` (1) | Unlabeled (`-1`) | Teks Kosong | Median Kata | p95 Kata |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw `train` | 67.349 | 29.780 (44.22%) | 37.569 (55.78%) | 0 | 0 | 7.0 | 26.0 |
| Raw `validation` | 872 | 428 (49.08%) | 444 (50.92%) | 0 | 0 | 19.0 | 34.45 |
| Raw `test` | 1.821 | 0 | 0 | 1.821 | 0 | 18.0 | 35.0 |
| **Post-filter `fit` (90% clean train)** | **60.275** | 26.678 (44.26%) | 33.597 (55.74%) | 0 | 0 | 7.0 | 26.0 |
| **Post-filter `tune` (10% clean train)** | **6.698** | 2.965 (44.27%) | 3.733 (55.73%) | 0 | 0 | 7.0 | 26.0 |
| **Post-filter `final_labeled` (`validation`)** | **872** | 428 (49.08%) | 444 (50.92%) | 0 | 0 | 19.0 | 34.45 |
| **Post-filter `predict_only` (`test`)** | **1.821** | — | — | 1.821 | 0 | 18.0 | 35.0 |
| **Excluded (`train`)** | **376** | — | — | 0 | 0 | 1.0 | 3.0 |

### 2.3 Aturan Penyaringan, Duplikasi, dan Audit Kebocoran
1. **Duplikasi & konflik internal `train`:** Ditemukan **371** kelompok duplikat (**371** baris ekstra di luar 66.978 kunci unik). Sebanyak **5 kelompok (10 baris)** memiliki label konflik `0` dan `1` (`"laughably"` idx 1433 & 54844; `"the only reason"` idx 8493 & 66327; `"excruciatingly"` idx 10928 & 30663; `"sleeper"` idx 18521 & 38655; `"sillier"` idx 38764 & 42877). Seluruh 10 baris konflik dikeluarkan (`conflicting_label_group`), sedangkan untuk kelompok duplikat konsisten dipertahankan satu perwakilan dengan `row_index` terkecil dan **366** baris duplikat lainnya dikeluarkan (`duplicate_in_train`).
2. **Pembagian stratifikasi:** Sisa `66.973` baris bersih dibagi 90%/10% dengan `StratifiedShuffleSplit(seed=42)` menjadi `fit` (`60.275`) dan `tune` (`6.698`).
3. **Audit overlap lintas split:**
   - `train` vs `validation`: **0** kunci overlap (baik sebelum maupun sesudah penyaringan).
   - `validation` vs `test`: **0** kunci overlap.
   - `fit` vs `tune`: **0** kunci overlap.
   - `train` vs `test`: **2** kunci overlap (`"no . ."` pada `train[3577]` / `test[1256]` dan `"what 's next ?"` pada `train[26224]` / `test[986]`). Kedua contoh tetap dicatat untuk kehati-hatian saat menafsirkan prediksi `test`.
4. **Pergeseran panjang (`train` vs `validation`):** Median panjang pada `train` awal adalah **7.0 kata** (p95 = **26.0**), sedangkan pada `validation` adalah **19.0 kata** (p95 = **34.45**), atau **2.71x** lebih panjang.

---

## 3. Metode

### 3.1 Preprocessing dan Penanganan Negasi
Implementasi berada di [src/preprocessing.py](src/preprocessing.py) dan dibungkus langsung dalam `TfidfVectorizer` di dalam `Pipeline` scikit-learn sehingga kosakata, bobot IDF, dan preprocessing ikut tersimpan di [outputs/models/selected_model.joblib](outputs/models/selected_model.joblib):

- **Normalisasi:** Unicode NFKC, penyatuan apostrof/kutip lengkung ke ASCII `'`, huruf kecil (`lower()`), dan perapian spasi.
- **Konsistensi kontraksi negasi (`isn't` vs `is n't`):** SST-2 memakai format spasi Penn Treebank (`is n't`, `ca n't`, `wo n't`, `it 's`), sedangkan input pengguna umum memakai bentuk gabung (`isn't`, `can't`, `won't`, `it's`). Preprocessor menyatukan keduanya menjadi `"is n't"`, `"can n't"`, `"will n't"`, `"it 's"` sehingga menghasilkan token dan n-gram kata yang identik.
- **Tokenisasi penjaga negasi & tanda baca sentimen:** Pola regex `(?u)(?:n't|'[a-z]+|[a-z0-9]+(?:[-'][a-z0-9]+)*|[!?])` mengekstrak `n't` sebagai satu token utuh (menghindari perilaku default `TfidfVectorizer` yang membuang huruf tunggal `n` dan `t`), tidak menghapus *stopwords* (mempertahankan `not`, `no`, `never`, `neither`, `nor`, `without`), menjaga kata 1-karakter, serta mempertahankan tanda seru `!` dan tanda tanya `?`.

### 3.2 Baseline, Kandidat, Perangkat, dan Prosedur Pemilihan
- **Lingkungan eksekusi aktual (tercatat di [outputs/effective_config.json](outputs/effective_config.json)):**
  - Python `3.15.2` (`.venv`), `scikit-learn==1.9.1`, `datasets==5.2.0`, `matplotlib==3.11.2`, `streamlit==1.68.0`.
  - Perangkat komputasi: `cpu` (`AMD64 Family 25 Model 80 Stepping 0`, 16 thread logis, RAM `15.86 GB`, Windows 11).
  - Seed: `42` (split dan pelatihan).
- **Kandidat yang diuji pada `fit` ($n=60.275$) dan dievaluasi pada `tune` ($n=6.698$):**
  1. `majority_baseline` (`MajorityBaselineClassifier`): prediktor tanpa fitur, mempelajari kelas mayoritas `positive` (`55.7395%` pada `fit`).
  2. `tfidf_word_logreg_c0.5`: Word TF-IDF `(1, 2)`, `min_df=2`, `sublinear_tf=True` + `LogisticRegression(C=0.5, max_iter=1000)`.
  3. `tfidf_word_logreg_c2.0`: Word TF-IDF `(1, 2)` + `LogisticRegression(C=2.0, max_iter=1000)`.
  4. `tfidf_word_char_logreg_c2.0`: `FeatureUnion` Word TF-IDF `(1, 2)` + Char-wb TF-IDF `(3, 5)` (`min_df=3`) + `LogisticRegression(C=2.0, max_iter=1000)`.
  5. `tfidf_word_char_linearsvc_c0.5`: `FeatureUnion` Word `(1, 2)` + Char-wb `(3, 5)` + `LinearSVC(C=0.5, max_iter=3000)`.
  6. `tfidf_word_char_linearsvc_c1.0`: `FeatureUnion` Word `(1, 2)` + Char-wb `(3, 5)` + `LinearSVC(C=1.0, max_iter=3000)`.
- **Aturan pemilihan ([outputs/training/selection.json](outputs/training/selection.json)):** Memilih kandidat non-baseline dengan `tune_macro_f1` tertinggi (dibulatkan 4 desimal); jika seri, dipilih pipeline dengan `complexity_rank` lebih rendah. Seluruh model konvergen tanpa peringatan (`status = success`).

---

## 4. Hasil Evaluasi

### 4.1 Perbandingan pada Split Validasi Internal (`tune`, $n = 6.698$)
Sumber: [outputs/training/experiments.csv](outputs/training/experiments.csv).

| Model | Peran | Rank Kompleksitas | Ukuran Fitur | Durasi (s) | `tune` Macro-F1 | `tune` Accuracy | `neg` F1 | `pos` F1 | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `majority_baseline` | Baseline | 0 | 0 | 0.0081 | 0.3579 | 0.5573 | 0.0000 | 0.7158 | success |
| `tfidf_word_logreg_c0.5` | Kandidat | 1 | 73.052 | 6.2103 | 0.8935 | 0.8956 | 0.8785 | 0.9085 | success |
| `tfidf_word_logreg_c2.0` | Kandidat | 1 | 73.052 | 6.2592 | 0.9201 | 0.9212 | 0.9110 | 0.9293 | success |
| `tfidf_word_char_logreg_c2.0` | Kandidat | 2 | 132.993 | 19.9629 | 0.9241 | 0.9251 | 0.9155 | 0.9326 | success |
| `tfidf_word_char_linearsvc_c0.5` | Kandidat | 2 | 132.993 | 17.5755 | 0.9319 | 0.9327 | 0.9247 | 0.9391 | success |
| **`tfidf_word_char_linearsvc_c1.0`** | **Terpilih** | **2** | **132.993** | **16.2543** | **0.9323** | **0.9331** | **0.9251** | **0.9396** | **success** |

Penambahan n-gram karakter `char_wb (3, 5)` meningkatkan macro-F1 dari `0.9201` ke `0.9241` pada LogisticRegression, dan `LinearSVC(C=1.0)` mencapai `0.9323` (`+0.0004` di atas `C=0.5`), sehingga dikunci sebagai model terpilih sebelum menyentuh evaluasi akhir.

### 4.2 Evaluasi Akhir Terkunci (`final_labeled` / `validation` Resmi, $n = 872$)
Sumber: [outputs/metrics/final.json](outputs/metrics/final.json) dan [outputs/predictions/evaluation.jsonl](outputs/predictions/evaluation.jsonl) (aturan pembulatan: 4 angka di belakang koma untuk rasio metrik, 2 angka untuk persentase baris confusion matrix).

| Model | Split | Support | Macro-F1 | Accuracy | `negative` (P / R / F1 / Supp) | `positive` (P / R / F1 / Supp) |
|---|---|---:|---:|---:|---|---|
| `majority_baseline` | `final_labeled` | 872 | 0.3374 | 0.5092 | 0.0000 / 0.0000 / 0.0000 / 428 | 0.5092 / 1.0000 / 0.6748 / 444 |
| **`tfidf_word_char_linearsvc_c1.0`** | **`final_labeled`** | **872** | **0.8265** | **0.8268** | **0.8420 / 0.7967 / 0.8187 / 428** | **0.8137 / 0.8559 / 0.8342 / 444** |
| **Selisih (Selected − Baseline)** | `final_labeled` | 872 | **+0.4891** | **+0.3176** | +0.8187 F1 | +0.1594 F1 |

Confusion matrix pada `final_labeled` (urutan baris & kolom: `negative`, `positive`):
- True `negative` (428): **341** benar (`79.67%`), **87** salah diprediksi `positive` (`20.33%`).
- True `positive` (444): **64** salah diprediksi `negative` (`14.41%`), **380** benar (`85.59%`).

### 4.3 Evaluasi Menurut Kelompok Panjang (Batas Kuartil dari `fit`)
| Kelompok Panjang (berdasarkan kuartil `fit`) | Support (`final_labeled`) | Neg / Pos | Selected Macro-F1 | Selected Accuracy | Baseline Macro-F1 | Catatan |
|---|---:|---|---:|---:|---:|---|
| `1-3 words (Q1)` | 3 | 2 / 1 | 0.4000 | 0.6667 | 0.2500 | Support sangat kecil ($n=3$) |
| `4-7 words (Q2)` | 62 | 38 / 24 | 0.9156 | 0.9194 | 0.2791 | Mendekati performa `tune` |
| `8-13 words (Q3)` | 174 | 86 / 88 | 0.8387 | 0.8391 | 0.3359 | Penurunan bertahap |
| `14+ words (Q4)` | 633 | 302 / 331 | 0.8142 | 0.8152 | 0.3434 | 72.6% data `validation` |

Tidak ada kelompok tanpa dukungan; seluruh 4 kelompok memiliki kedua kelas. Terlihat jelas bahwa pada cuplikan sepanjang distribusi `fit` (`4-7 kata`), model mencapai `macro-F1 = 0.9156`, sedangkan pada kalimat panjang (`14+ kata`) yang mendominasi `validation` (`72.6%`), macro-F1 turun menjadi `0.8142`.

---

## 5. Visualisasi dan Pemeriksaan Kesalahan

### 5.1 Visualisasi Wajib
Seluruh grafik dihasilkan melalui `python run.py visualize` di `outputs/figures/`:

![Perbandingan Kandidat Model pada Split Tune](outputs/figures/03_validation_model_comparison.png)

![Confusion Matrix Evaluasi Akhir pada final_labeled](outputs/figures/04_final_confusion_matrix.png)

- [01_label_distribution.png](outputs/figures/01_label_distribution.png): Memperlihatkan rasio kelas pada `fit` (`44.3%` negative vs `55.7%` positive) dan `tune` identik berkat stratifikasi, sementara `final_labeled` lebih seimbang (`49.1%` vs `50.9%`).
- [02_snippet_lengths.png](outputs/figures/02_snippet_lengths.png): Menunjukkan pergeseran panjang drastis antara `fit`/`tune` (median `7.0` kata, p95 `26.0`) dan `final_labeled`/`predict_only` (median `19.0`/`18.0` kata, p95 `34.5`/`35.0`).
- [03_validation_model_comparison.png](outputs/figures/03_validation_model_comparison.png): Menegaskan dominasi kombinasi fitur kata+karakter dan `LinearSVC(C=1.0)` (`0.9323`) di atas regresi logistik berbasis kata saja (`0.8935`–`0.9201`) serta jauh di atas baseline (`0.3579`).
- [04_final_confusion_matrix.png](outputs/figures/04_final_confusion_matrix.png): Memperlihatkan sedikit bias prediksi ke kelas `positive` (87 *false positive* vs 64 *false negative*), sejalan dengan prior kelas `fit` yang lebih banyak positif (`55.7%`) dan kecenderungan kalimat panjang yang memuat pujian parsial sebelum kritik.

### 5.2 Pemeriksaan Kesalahan Kualitatif pada `final_labeled`
Aturan pemilihan contoh: seluruh `872` prediksi pada `final_labeled` dikelompokkan ke `negation`, `mixed_sentiment`, dan `weak_or_implicit_sentiment`; untuk setiap kategori dipilih **5 kesalahan dengan margin keyakinan tertinggi** serta **3 prediksi benar** sebagai pembanding ([outputs/metrics/final.json](outputs/metrics/final.json)). Total kesalahan adalah **151 / 872** (`17.32%`).

| Kategori Pemeriksaan | Error | Benar | Total | Error Rate Kategori | Contoh Error Ditinjau | Contoh Benar Ditinjau |
|---|---:|---:|---:|---:|---:|---:|
| `negation` | 52 | 145 | 197 | 26.40% | 5 | 3 |
| `mixed_sentiment` | 24 | 83 | 107 | 22.43% | 5 | 3 |
| `weak_or_implicit_sentiment` | 75 | 493 | 568 | 13.20% | 5 | 3 |

Contoh pengamatan representatif (kualitatif):
1. **Negasi jarak jauh & negasi ganda (Gagal vs Berhasil):**
   - *Gagal* (`idx=173`, true `negative`, pred `positive`, margin `1.7715`): `"determined to be fun , and bouncy , with energetic musicals , the humor did n't quite engage this adult . "` — Klausa pembuka berisi kata positif kuat (`fun`, `bouncy`, `energetic`), sementara negasi `did n't quite engage` muncul di akhir kalimat.
   - *Gagal* (`idx=749`, true `positive`, pred `negative`, margin `1.3982`): `"a working class `` us vs. them '' opera that leaves no heartstring untugged and no liberal cause unplundered . "` — Negasi ganda (`no ... untugged`) bermakna pujian idiomatik, namun token `no` dan kata bernada negatif mendominasi skor linier.
   - *Berhasil* (`idx=707`, true `negative`, pred `negative`, margin `2.9166`): `"no telegraphing is too obvious or simplistic for this movie . "` — Ketika kata negatif eksplisit muncul berdekatan dengan `no`, model memprediksi tepat.
2. **Sentimen campuran / klausa kontras (`although`, `but`, `while`):**
   - *Gagal* (`idx=544`, true `negative`, pred `positive`, margin `2.6879`): `"although huppert 's intensity and focus has a raw exhilaration about it , the piano teacher is anything but fun . "` — Klausa konsesif `although ... raw exhilaration` mendominasi n-gram positif, dan model bag-of-ngrams gagal memahami idiom penegas negatif `anything but fun`.
   - *Berhasil* (`idx=383`, true `positive`, pred `positive`, margin `2.5859`): `"a warm but realistic meditation on friendship , family and affection . "` — Kedua sisi kontras bernuansa positif/netral sehingga mudah diprediksi.
3. **Petunjuk sentimen lemah / sarkasme / metafora:**
   - *Gagal* (`idx=118`, true `negative`, pred `positive`, margin `1.0941`): `"every nanosecond of the the new guy reminds you that you could be doing something else far more pleasurable . "` — Kritik sarkastik tanpa kata negatif eksplisit; kata `pleasurable` justru mendorong skor ke positif.
   - *Gagal* (`idx=93`, true `positive`, pred `negative`, margin `0.9716`): `"if steven soderbergh 's \` solaris ' is a failure it is a glorious failure . "` — Frasa `glorious failure` mengandung dua kali token `failure` yang bobot negatifnya mengalahkan `glorious`.

**Keterbatasan utama:** Model TF-IDF + `LinearSVC` bersifat aditif (*bag-of-ngrams*) sehingga tidak memodelkan cakupan sintaksis negasi (*negation scope*), bobot klausa utama vs anak kalimat konsesif (`although ...`), serta ironi/sarkasme pada kalimat ulasan panjang.

---

## 6. Reproduksi dan Penggunaan

### 6.1 Lingkungan Virtual dan Smoke Run
Proyek dijalankan menggunakan virtual environment `.venv` dengan Python `3.15.2` dan dependensi terpin pada [requirements.txt](requirements.txt). Untuk uji cepat (*smoke run*) yang membatasi subset secara deterministik di dalam masing-masing split (`fit=600`, `tune=120`, `final_labeled=120`, `predict_only=60`) dengan keluaran terpisah di `outputs/smoke`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --help
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke prepare --seed 42 --smoke
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke train --seed 42
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke evaluate
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke visualize
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke predict --input examples/inference.jsonl --output outputs/smoke/predictions/examples.jsonl
```

### 6.2 Urutan Perintah Pipeline Penuh (Hasil pada Laporan Ini)
```powershell
.\.venv\Scripts\python.exe run.py prepare --seed 42
.\.venv\Scripts\python.exe run.py train --seed 42
.\.venv\Scripts\python.exe run.py evaluate
.\.venv\Scripts\python.exe run.py visualize
.\.venv\Scripts\python.exe run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

### 6.3 Contoh Inferensi Mandiri dan Validasi Input
Skrip `predict` memuat ulang [outputs/models/selected_model.joblib](outputs/models/selected_model.joblib) dan [outputs/models/selected_model_meta.json](outputs/models/selected_model_meta.json) dalam proses baru. Keluaran untuk 6 contoh buatan baru di [examples/inference.jsonl](examples/inference.jsonl) tersimpan di [outputs/predictions/examples.jsonl](outputs/predictions/examples.jsonl):

| Input `sentence` | `label_id` | `label` | `score` | `score_type` |
|---|---:|---|---:|---|
| `"The film starts slowly but ends beautifully."` | 1 | `positive` | 0.189729 | `margin` |
| `"A breathtaking visual feast with unforgettable performances!"` | 1 | `positive` | 2.010392 | `margin` |
| `"This sequel isn't funny, isn't scary, and wastes a talented cast."` | 0 | `negative` | 1.763291 | `margin` |
| `"I would never recommend this dull and disjointed mess."` | 0 | `negative` | 1.821939 | `margin` |
| `"Despite a few clumsy scenes, the heart and humor shine through."` | 1 | `positive` | 0.603090 | `margin` |
| `"Not terrible, just painfully forgettable from start to finish."` | 0 | `negative` | 2.194914 | `margin` |

Uji input invalid terpisah (spasi saja dan skema salah) menghasilkan kode keluar `2` dengan pesan bernomor baris:
- Spasi saja pada baris 2: `ERROR: Line 2: Field 'sentence' must not be empty or whitespace-only.`
- Kunci `sentence` hilang pada baris 1: `ERROR: Line 1: Missing required field 'sentence'.`

### 6.4 Aplikasi Streamlit Tema Gelap dan Screenshot
Aplikasi interaktif [app.py](app.py) memakai konfigurasi tema gelap pada [.streamlit/config.toml](.streamlit/config.toml) (`[theme] base = "dark"`) dan dapat dijalankan dari root proyek dengan:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Seluruh 4 halaman telah diuji pada ukuran desktop (`1440×900`), mencakup pengujian input valid kontraksi negasi, penolakan input spasi saja, pemeriksaan seluruh grafik/tabel, serta pengambilan screenshot PNG *full-page*:
1. Halaman **Interactive Inference**: [outputs/screenshots/inference.png](outputs/screenshots/inference.png)
2. Halaman **Dataset & Split Audit**: [outputs/screenshots/data-audit.png](outputs/screenshots/data-audit.png)
3. Halaman **Model Evaluation**: [outputs/screenshots/evaluation.png](outputs/screenshots/evaluation.png)
4. Halaman **Error Analysis & Test**: [outputs/screenshots/error-analysis.png](outputs/screenshots/error-analysis.png)

### 6.5 Tautan Artefak Utama
- Titik masuk CLI & aplikasi: [run.py](run.py), [app.py](app.py), [requirements.txt](requirements.txt)
- Audit & pembagian data: [outputs/data_audit.json](outputs/data_audit.json), [outputs/splits/assignments.jsonl](outputs/splits/assignments.jsonl), [outputs/splits/manifest.json](outputs/splits/manifest.json)
- Pelatihan & model tersimpan: [outputs/training/experiments.csv](outputs/training/experiments.csv), [outputs/training/selection.json](outputs/training/selection.json), [outputs/effective_config.json](outputs/effective_config.json), [outputs/models/selected_model.joblib](outputs/models/selected_model.joblib), [outputs/models/baseline_majority.joblib](outputs/models/baseline_majority.joblib)
- Evaluasi & prediksi: [outputs/metrics/final.json](outputs/metrics/final.json), [outputs/predictions/evaluation.jsonl](outputs/predictions/evaluation.jsonl), [outputs/predictions/official_test.jsonl](outputs/predictions/official_test.jsonl), [outputs/predictions/examples.jsonl](outputs/predictions/examples.jsonl)
