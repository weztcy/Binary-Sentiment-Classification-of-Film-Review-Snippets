# Binary Sentiment Classification of Film Review Snippets

## 1. Tujuan dan definisi selesai

Klasifikasikan cuplikan ulasan film berbahasa Inggris menjadi `negative` atau `positive`. Hasilnya mencakup model yang bisa dipakai pada cuplikan baru, evaluasi berlabel, serta prediksi untuk test resmi.

Kerjakan proyek dari direktori ini. Mulai dengan memeriksa data lokal, jalankan pelatihan dan evaluasi, muat ulang model untuk inferensi, lalu selesaikan visualisasi dan laporan. Simpan metrik dan contoh prediksi dari eksekusi yang benar-benar dijalankan. Jika model utama kalah dari baseline, laporkan perbandingan akhir apa adanya. Gunakan temuan dari validasi untuk membantu menjelaskan selisih.

## 2. Penyiapan lingkungan

1. Periksa versi Python, RAM, ruang disk, dan perangkat komputasi yang tersedia. Gunakan lingkungan virtual dengan versi Python yang kompatibel dengan dependensi proyek. Catat versi Python dan perangkat yang benar-benar dipakai.
2. Buat `requirements.txt` berisi dependensi yang dipakai beserta versinya. Gunakan `datasets` untuk membaca data lokal, pustaka pemodelan yang diperlukan untuk metode di bawah, dan pustaka plotting yang dapat berjalan tanpa antarmuka grafis.
3. Buat `run.py` sebagai titik masuk utama dengan subperintah `prepare`, `train`, `evaluate`, `visualize`, dan `predict`. Pisahkan implementasi ke modul jika membantu keterbacaan. Resolusikan lokasi data dan output dari direktori proyek ini. Sediakan opsi global `--output-dir` agar smoke run dan eksperimen terpisah dapat memakai lokasi keluaran sendiri.
4. Untuk smoke run, gunakan sejumlah kecil baris dari split train dan split tuning. Periksa bahwa pemuatan data, pelatihan singkat, penyimpanan model, pemuatan ulang, serta prediksi berjalan. Simpan hasil terpisah memakai `--output-dir outputs/smoke` dan dokumentasikan cara menentukan subset smoke run.

Contoh urutan perintah dari root proyek setelah kode dan dependensi tersedia.

```text
python -m pip install -r requirements.txt
python run.py --help
python run.py prepare --seed 42
python run.py train --seed 42
python run.py evaluate
python run.py visualize
python run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

Mulai dengan seed `42` dan simpan seed yang dijalankan di konfigurasi. Jika perlu membatasi komputasi, lakukan pilot sebelum pelatihan penuh. Tetapkan ukuran subset secara deterministik di dalam split masing-masing dan simpan ID yang digunakan. Pertahankan aturan pengelompokan dan prosedur evaluasi di bagian berikut. Jelaskan cakupan hasil dan ukuran aktual jika memakai subset.

## 3. Kontrak dataset

SST-2 menyediakan 67.349 baris `train`, 872 baris `validation`, dan 1.821 baris `test`. Gunakan `sentence` sebagai input, `label` sebagai target, dan `idx` sebagai ID bawaan. Ambil pemetaan label dari metadata. Semua label pada `test` lokal bernilai `-1`.

- Muat dataset lokal memakai `datasets.load_from_disk("dataset")`. Cocokkan split, kolom, tipe, dan ukuran awal dengan `dataset/manifest.json` serta metadata split. Catat nama sumber, konfigurasi, dan revisi.
- Kerjakan normalisasi, pembagian data, dan pembuatan fitur di kode proyek. Simpan seluruh turunan di luar `dataset/` agar salinan sumber tetap dapat dimuat ulang.
- Tetapkan ID stabil. Gunakan ID bawaan bila tersedia. Sertakan nama split asal dan indeks baris asal dalam tabel pembagian agar setiap contoh dapat ditelusuri.

## 4. Audit dan pembagian data

### Pemeriksaan

1. Hitung teks kosong, nilai label, distribusi kelas, dan distribusi panjang cuplikan dalam kata per split. Laporkan jumlah label `-1` secara terpisah.
2. Buat kunci duplikasi dengan normalisasi Unicode NFKC, pelipatan huruf besar/kecil, dan perapian spasi untuk audit. Hitung ulang 371 baris tambahan yang mengulang teks dalam train dan lima kelompok dengan label konflik. Laporkan overlap teks di setiap pasangan split.
3. Ukur pergeseran panjang train dan validation. Median pada data awal sekitar 7 kata di train dan 19 kata di validation.

### Split, duplikasi, dan kebocoran

1. Pakai `validation` resmi sebagai evaluasi akhir berlabel dan pertahankan seluruh baris evaluasi yang valid. Jadikan `test` resmi sebagai data prediksi tanpa skor.
2. Keluarkan dari train sumber kunci teks yang muncul di validation resmi. Keluarkan kelompok berlabel konflik dari train, dan pilih satu perwakilan dengan indeks asli terkecil untuk tiap kelompok lain yang isinya sama.
3. Sisihkan sekitar 10% train tersaring untuk pemilihan model dengan stratifikasi label dan seed tetap. Rekam peran `fit`, `tune`, `final_labeled`, dan `predict_only`. Audit overlap dengan test resmi dan catat saat menafsirkan prediksi test.

### Artefak tahap prepare

- Simpan `outputs/data_audit.json` dengan skema, ukuran awal dan akhir, data kosong atau invalid, jumlah duplikasi dan overlap, aturan penyaringan, serta statistik yang diperlukan oleh visualisasi.
- Simpan `outputs/splits/assignments.jsonl` dengan `source_split`, `row_index`, `example_id`, dan `role` untuk setiap baris. Untuk baris yang dikeluarkan, cantumkan `reason`. Simpan seed dan identitas daftar pembagian agar train dan evaluate memuat daftar yang sama.
- Periksa bahwa data yang dipakai pada train, tuning, dan evaluasi akhir memiliki pembagian sesuai aturan di atas. Periksa kelas, label, atau kelompok yang diperlukan masih terwakili setelah penyaringan. Tetapkan keputusan sebelum memeriksa skor evaluasi akhir.

## 5. Preprocessing, baseline, dan pelatihan

### Preprocessing

1. Rapikan spasi, pertahankan negasi seperti `not` dan tanda baca yang mungkin membawa sentimen. Pastikan tokenisasi n-gram kata menangani kontraksi seperti `isn't` secara konsisten. Dokumentasikan perilaku tokenizer pada negasi.
2. Gunakan pipeline TF-IDF dan classifier agar kosakata, IDF, serta preprocessing ikut tersimpan. Uji n-gram kata `(1, 2)` dan, bila digunakan, n-gram karakter bertanda batas kata seperti `(3, 5)`.

### Eksperimen dan pemilihan model

1. Jalankan prediktor kelas mayoritas sebagai pembanding tanpa fitur. Catat kelas mayoritas yang dipelajari dari train.
2. Latih TF-IDF kata dan regresi logistik. Uji sedikitnya dua nilai regularisasi jika komputasi memungkinkan, misalnya `C=0.5` dan `C=2`. Bandingkan dengan model TF-IDF gabungan kata dan karakter atau linear SVM.
3. Pilih kandidat berdasarkan macro-F1 pada `tune`. Jika skornya sama hingga presisi yang dilaporkan, gunakan kandidat dengan pipeline lebih sederhana. Simpan label, konfigurasi tokenisasi, dan kelas model sesuai urutan yang digunakan saat fit.

- Latih baseline dan kandidat pada data train yang ditetapkan. Fit transformasi yang mempelajari statistik, kosakata, bobot, atau parameter di train. Pakai validasi untuk pemilihan kandidat, hyperparameter, ambang, checkpoint, dan aturan decoding. Kunci konfigurasi sebelum tahap evaluasi akhir.
- Catat setiap eksperimen di `outputs/training/experiments.csv`, termasuk nama model, parameter, jumlah contoh, seed, durasi, metrik validasi, dan status. Catat peringatan seperti kegagalan konvergensi atau checkpoint yang berhenti lebih awal. Simpan keputusan dan alasan pemilihan di `outputs/training/selection.json`.
- Simpan baseline yang dapat dijalankan ulang dan model terpilih di `outputs/models/`. Sertakan preprocessing, tokenizer atau kosakata, daftar label, ambang, serta pengaturan decoding jika dipakai. Jika baseline tidak memerlukan bobot, simpan konfigurasi dan aturan yang cukup untuk menjalankannya kembali. Simpan konfigurasi efektif di `outputs/effective_config.json`, termasuk revisi data dan referensi pembagian.
- Jika suatu tahap gagal, simpan catatan penyebab dan konfigurasi. Lanjutkan dengan konfigurasi yang layak atau checkpoint lengkap. Gunakan satu pasangan model dan pembagian yang jelas ketika menghasilkan prediksi, metrik, dan grafik akhir.

## 6. Evaluasi akhir dan pemeriksaan kesalahan

1. Pada `final_labeled`, laporkan macro-F1 sebagai metrik utama, accuracy, precision, recall, F1, dan jumlah contoh per kelas. Buat confusion matrix dengan urutan `negative` dan `positive`. Pakai satu urutan ini di tabel, grafik, dan kode.
2. Kelompokkan cuplikan berdasarkan panjang yang ditentukan dari distribusi train, lalu hitung dukungan dan macro-F1 per kelompok. Tinjau kesalahan pada negasi, sentimen campuran, dan cuplikan dengan petunjuk sentimen lemah. Laporkan jumlah contoh yang ditinjau per kategori.
3. Jalankan inferensi model terpilih pada seluruh `test` resmi. Simpan `outputs/predictions/official_test.jsonl` berisi `idx`, `label_id`, dan `label` untuk setiap baris serta skor jika model menyediakannya. Pastikan 1.821 prediksi selaras dengan urutan atau ID input. Jelaskan di laporan bahwa metrik berlabel berasal dari validation resmi.

- Jalankan baseline dan model terpilih pada ID evaluasi akhir yang sama setelah keputusan dikunci. Beri nama split yang benar pada semua tabel dan grafik. Laporkan jumlah contoh yang mendasari setiap metrik atau kelompok.
- Simpan angka akhir di `outputs/metrics/final.json`. Simpan satu baris per contoh per model di `outputs/predictions/evaluation.jsonl`, dengan ID, model, split, target, keluaran, dan skor yang diperlukan untuk menghitung ulang metrik. Catat aturan pembulatan, satuan, dan kelompok tanpa dukungan.
- Pilih contoh pemeriksaan dengan aturan yang dicatat. Sertakan contoh berhasil dan gagal sejauh tersedia, kaitkan temuan dengan hipotesis yang dapat diperiksa, dan bedakan pengamatan kualitatif dari hasil metrik agregat.

## 7. Inferensi dari model tersimpan

- Masukan minimal per baris adalah `{"sentence":"The film starts slowly but ends beautifully."}`. Kembalikan `label_id` dan `label`. Jika menyertakan skor, tulis apakah skornya probabilitas atau margin.
- Uji satu contoh positif, satu negatif dengan negasi, serta input berupa spasi saja. Cek bahwa pemetaan kode ke nama label sama dengan metadata.

- Buat `examples/inference.jsonl` dengan contoh buatan baru yang sesuai skema. Jalankan `predict` dalam proses baru dan periksa format serta jumlah keluaran sesuai input valid.
- Berikan pesan yang mencantumkan nomor baris dan penyebab jika input kosong atau skemanya salah. Gunakan artefak tersimpan untuk menjalankan preprocessing, pemetaan label, ambang, dan decoding yang sama dengan evaluasi.

## 8. Visualisasi PNG wajib

| Berkas | Isi |
|---|---|
| `01_label_distribution.png` | Jumlah dan proporsi label pada fit, tune, dan final berlabel. |
| `02_snippet_lengths.png` | Panjang cuplikan dalam kata, median dan p95 menurut peran data. |
| `03_validation_model_comparison.png` | Macro-F1 semua kandidat dan baseline pada tune. |
| `04_final_confusion_matrix.png` | Confusion matrix model terpilih pada final berlabel, dengan jumlah dan persentase per baris. |

Hasilkan gambar dengan `python run.py visualize` dari audit, prediksi, dan metrik yang tersimpan. Simpan setiap gambar sebagai PNG di `outputs/figures/`. Beri judul, satuan, label sumbu, legenda, dan nama split sesuai kebutuhan. Pastikan gambar dapat dibuka, angka cocok dengan artefak sumber, dan panel, label, serta legenda terbaca utuh pada ukuran ekspor. Masukkan gambar yang paling informatif ke laporan dan tautkan PNG lainnya memakai path relatif.

## 9. Aplikasi Streamlit wajib

1. Buat aplikasi Streamlit sebagai bagian wajib dari proyek agar pengguna dapat mencoba inferensi dengan input sendiri dan melihat hasilnya secara interaktif.
2. Pakai model, preprocessing, dan ambang atau decoding yang disimpan oleh pipeline. Sediakan validasi input, pesan kesalahan yang terbaca, dan hasil yang sesuai kontrak inferensi. Gunakan `.streamlit/config.toml` dengan tema berikut.

   ```toml
   [theme]
   base = "dark"
   ```

3. Jalankan aplikasi dengan perintah yang didokumentasikan, misalnya `python -m streamlit run app.py`. Buka setiap halaman di browser pada ukuran desktop, coba input valid dan invalid, serta periksa navigasi dan tampilan tema gelap.
4. Inventarisasi semua halaman yang dapat diakses. Pada setiap halaman, tampilkan hasil representatif, tunggu grafik dan konten dinamis selesai dirender, buka bagian yang diperlukan, lalu gulir untuk memuat konten yang muncul saat digulir. Atur teks, tabel, dan grafik agar semua konten penting dapat terlihat tanpa gulir horizontal atau panel internal yang menyembunyikan hasil.
5. Ambil satu screenshot PNG *full-page* untuk setiap halaman, dari bagian teratas sampai terbawah. Simpan sebagai `outputs/screenshots/<nama-halaman>.png`. Buka kembali setiap gambar dan cek bagian atas, tengah, dan bawah untuk memastikan konten lengkap, terbaca, serta bebas dari bagian terpotong, tumpang tindih, atau pemuatan yang belum selesai. Ulangi tangkapan jika ada masalah. Tautkan seluruh screenshot dan sebutkan cara menjalankan aplikasi di laporan.

## 10. Isi final_report.md

Buat `final_report.md` di root proyek setelah menjalankan eksperimen. Sertakan bagian berikut.

1. **Ringkasan hasil** — tujuan, model terpilih, metrik utama aktual, dan temuan terpenting.
2. **Data dan pembagian** — sumber, revisi, skema, tabel ukuran sebelum dan sesudah penyaringan, strategi split, dan hasil audit risiko kebocoran.
3. **Metode** — preprocessing, baseline, kandidat, pengaturan pelatihan, perangkat, seed, prosedur pemilihan, dan alasan keputusan.
4. **Hasil evaluasi** — tabel baseline dan model terpilih, ukuran setiap split, metrik utama dan pendukung, serta selisih performa. Pisahkan hasil validasi dari hasil evaluasi akhir. Jika evaluasi tidak dapat menghitung metrik tertentu, jelaskan sebabnya.
5. **Visualisasi dan pemeriksaan kesalahan** — gambar PNG, interpretasi yang terhubung dengan grafik, contoh prediksi dan referensi, serta pola kesalahan dan keterbatasan.
6. **Reproduksi dan penggunaan** — perintah lengkap yang benar-benar dipakai, contoh inferensi, tautan artefak utama. Sertakan perintah menjalankan aplikasi Streamlit dan tautan ke seluruh screenshot.

## 11. Pemeriksaan sebelum selesai

- [ ] `prepare`, `train`, `evaluate`, `visualize`, dan `predict` telah dijalankan dari root proyek dengan konfigurasi yang dicatat.
- [ ] Pembagian data, ukuran aktual, dan semua penyaringan dapat ditelusuri melalui artefak. Evaluasi membandingkan model pada ID yang sama dengan keputusan yang dikunci dari validasi.
- [ ] Baseline dan model terpilih menghasilkan prediksi evaluasi. Metrik dapat dihitung ulang dari prediksi dan konfigurasi evaluator.
- [ ] Model yang dimuat ulang dapat memproses contoh baru dalam proses terpisah. Pemeriksaan spesifik proyek di bagian inferensi telah dijalankan.
- [ ] Semua visualisasi wajib berupa PNG yang sudah dibuka dan diperiksa. `final_report.md` memuat angka aktual dan tautan lokalnya dapat dibuka.
- [ ] Aplikasi Streamlit tersedia, dapat dijalankan, dan memakai tema gelap, semua halaman telah diuji, dan setiap halaman memiliki screenshot PNG *full-page* yang utuh.
