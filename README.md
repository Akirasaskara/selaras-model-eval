# selaras-model-eval

Kit evaluasi untuk membandingkan **Gemini API** dan **model open source** pada tugas AI di proyek SelarasMargin (Tech League 2026 GDGoC IPB). Setelah dijalankan di Colab, kit ini menghasilkan tabel perbandingan dan rekomendasi layak atau tidak per model.

[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USERNAME/selaras-model-eval/blob/main/notebooks/selaras_model_eval.ipynb)

> Ganti `USERNAME` di badge ini dan di sel pertama notebook setelah repo dibuat.

## Struktur

```
src/eval_core.py                  prompt, penyedia model, skor, penilaian buta, keputusan, laporan
data/gold_a.jsonl                 kasus Tugas A (ekstraksi aturan dari teks pengumuman)
data/gold_c.jsonl                 skenario Tugas C (penjelasan selisih + draf pesan)
notebooks/selaras_model_eval.ipynb  notebook Colab
tests/test_harness.py             uji offline dengan penyedia tiruan
results/                          keluaran eksperimen (tidak ikut di-commit)
```

## Tugas yang diukur

- **Tugas A:** ekstrak SATU aturan biaya atau pajak dari teks menjadi JSON (jenis aturan, parameter, tanggal berlaku, kutipan sumber). Skor dihitung kode: JSON valid (ketat dan longgar), akurasi field, akurasi pengosongan (tidak menebak), halusinasi, kesetiaan kutipan, kestabilan, latensi p50 dan p95, token, dan biaya per 1.000 permintaan.
- **Tugas C:** jelaskan selisih estimasi vs aktual dan tulis draf pertanyaan sopan ke layanan penjual. Cek otomatis (kata terlarang, angka yang dikarang) ditambah penilaian manusia buta skala 1-5.

Tugas B (ekstraksi dari gambar) dan fine-tuning belum termasuk.

## Mulai cepat

Uji offline (tanpa jaringan, tanpa kunci API, tanpa GPU):

```bash
pip install -r requirements.txt pytest
python -m pytest -q
```

Eksperimen sungguhan: buka notebook di Colab (badge di atas), isi `GEMINI_API_KEY` lewat Colab Secrets, isi nama model, lalu jalankan berurutan.

## Alur 2 hari

1. **Hari 1, `SPLIT = "dev"`:** perbanyak `gold_a.jsonl` jadi 20 kasus (sekitar 30% diberi `"split": "test"`) dan `gold_c.jsonl` jadi 10 skenario. Setel prompt di `src/eval_core.py` hanya dari hasil set dev.
2. **Hari 2, `SPLIT = "test"`:** jalankan sekali untuk angka final. Dua orang menilai lembar Tugas C secara buta, lalu jalankan sel keputusan.

## Aturan keputusan (usulan, tetapkan sebelum melihat hasil)

Model open source dianggap layak untuk Tugas A jika JSON valid minimal 95%, akurasi field dalam 3 poin dari model referensi, akurasi pengosongan tidak lebih buruk, dan latensi p95 maksimal 15 detik. Untuk Tugas C, rubrik manusia rata-rata minimal 4,0 tanpa kata terlarang dan tanpa angka yang dikarang. Ambang bisa diubah lewat parameter `thresholds` pada `decide()`.

## Yang belum teruji

- Panggilan ke Gemini lewat SDK `google-genai` dan pemuatan model Hugging Face belum dijalankan oleh penyusun kit ini. Yang teruji hanya parser, skor, penilaian buta, keputusan, dan laporan, memakai penyedia tiruan.
- Nama model Gemini di notebook adalah placeholder. Cek ejaan dan harga di halaman resmi.
- `Qwen/Qwen2.5-7B-Instruct` hanya contoh yang mudah dimuat. Ganti dengan kandidat terbaru setelah memverifikasi ID, ukuran, dan lisensinya. Sebagian model (misalnya Gemma) butuh persetujuan lisensi dan `HF_TOKEN`.
- Dataset sekecil ini hanya indikatif. Laporkan jumlah kasus apa adanya.

## Privasi

Gunakan hanya data publik, sintetis, atau yang sudah ditutup. Jangan commit kunci API atau data seller asli. Menurut halaman harga yang dilihat penyusun, tier gratis Gemini API dapat memakai konten untuk meningkatkan produk Google. Baca syarat resmi sebelum mengunggah apa pun.

## Lisensi

Belum ditentukan. Pilih lisensi (misalnya MIT) sebelum repo dibuka untuk umum; tanpa lisensi, orang lain tidak punya hak memakai kode ini.
