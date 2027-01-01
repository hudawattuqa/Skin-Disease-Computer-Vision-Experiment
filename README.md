# DermaVision — Persiapan inference PanDerm Base

Paket ini disiapkan dari **Experiment 12 ViT PanDerm Base** (notebook hasil Test yang Anda unggah). Ini adalah pipeline *inference nyata*, **bukan simulasi**. Aplikasi **belum bisa menghasilkan prediksi asli sebelum file bobot `.pt` tersedia**.

## 1. Berkas yang wajib disiapkan

Dari Google Drive yang digunakan selama training:

`MyDrive/SkinDisease_Experiment12_panderm_base/ft_best_state.pt`

Salin berkas tersebut ke:

`DermaVision_Inference_Persiapan/weights/ft_best_state.pt`

**Gunakan `ft_best_state.pt`, BUKAN `panderm_bb_data6_checkpoint-499.pth` dan BUKAN `fe_head_best.pt`.** Bobot FT mencakup backbone + classifier delapan kelas. Bobot PanDerm pretrained asli tidak perlu diunduh lagi untuk inference.

File `.ipynb` dan PDF laporan **tidak berisi bobot 85 juta parameter**; keduanya tidak bisa menggantikan checkpoint.

## 2. Siapkan lingkungan

Gunakan Python 3.10–3.12. Pastikan PyTorch dan torchvision terinstal dengan versi saling cocok; untuk GPU NVIDIA, ikuti petunjuk instalasi PyTorch sesuai CUDA perangkat.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Siapkan kode resmi PanDerm sesuai versi training

```bash
python setup_panderm.py
```

Script akan mengambil repo resmi `https://github.com/SiyuanYan1/PanDerm` dan checkout commit `fd7a80748ba7fc3e203fed88f909f4689d0d6f24`, yang tercatat di notebook Experiment 12. Ini mencegah perubahan versi kode upstream mengubah hasil inference. Membutuhkan Git dan koneksi internet sekali saat setup.

## 4. Periksa file checkpoint

```bash
python check_checkpoint.py
```

Pemeriksaan memverifikasi `model_state_dict`, nama delapan kelas, dan bentuk head `(8,768)` tanpa memerlukan loading seluruh arsitektur.

## 5. Uji inference satu foto tanpa website

```bash
python cli_predict.py --image path/ke/foto_kulit.jpg
```

Prediksi akan berisi nama kelas dan **delapan skor softmax**. Perhatikan bahwa softmax bukan probabilitas diagnosis yang terkalibrasi.

## 6. Jalankan halaman Streamlit

```bash
streamlit run app.py
```

Foto diunggah di browser, diproses di server menggunakan model lokal, dan hasilnya diperlihatkan. Dalam kode ini tidak ada fitur penyimpanan foto/riwayat permanen. Saat model atau checkpoint belum disiapkan, tombol inferensi akan dinonaktifkan.

## 7. Rekap konfigurasi yang dicocokkan dengan training

| Aspek | Nilai dari notebook Experiment 12 |
|---|---|
| Arsitektur | `panderm_base_patch16_224`, official PanDerm source |
| Wrapper | `EightClassViT`: backbone + `nn.Linear(768,8)` |
| Checkpoint final | `ft_best_state.pt`, key `model_state_dict` |
| Input | RGB, resize menjaga rasio + padding hitam 224 × 224 |
| Normalisasi mean | `[0.485, 0.456, 0.406]` |
| Normalisasi std | `[0.228, 0.224, 0.225]` (sama persis notebook) |
| Mode | `eval()` + `inference_mode()`; CUDA autocast jika tersedia |
| Output | 8 logits → softmax → seluruh skor kelas |
| Model yang dipilih | Fine-tuning, berdasarkan validation Macro F1 |

Urutan kelas:
1. Acne
2. Actinic Keratosis
3. Eczema
4. Psoriasis
5. Skin Cancer
6. Tinea
7. Vitiligo
8. Warts

## 8. Validasi setelah checkpoint diterima

- Pastikan `check_checkpoint.py` lolos.
- Pastikan `cli_predict.py` menghasilkan 8 angka softmax dengan total mendekati 100%.
- Jalankan satu **gambar dari Validation** dan bandingkan outputnya dengan hasil yang dihitung ulang dalam notebook yang sama. Harus memakai checkpoint dan preprocessing yang identik; selisih float kecil pada GPU/CPU dapat terjadi.
- Ukur waktu pemuatan pertama (biasanya paling lambat) terpisah dari waktu inference foto berikutnya.
- Jika UI kembali menampilkan hasil lama setelah foto baru dipilih, periksa hash foto di `st.session_state`.

## 9. Catatan penting

- Skor softmax **bukan persentase keyakinan medis yang terkalibrasi**. Contohnya skor 80% tidak berarti 80% kepastian seseorang menderita penyakit tersebut.
- Sistem dilatih untuk delapan kelas; gambar di luar domain, gambar buruk, atau penyakit lain tetap dapat dipaksa menjadi salah satu dari delapan kelas. Karena itu, jangan gunakan untuk diagnosis mandiri.
- Jangan tampilkan label "Image Quality: Good" sebelum benar-benar memiliki modul penilaian kualitas gambar.
- Prototipe tidak mengirim gambar ke layanan luar, tetapi bila web di-*deploy* publik, tinjau kebijakan privasi, HTTPS, logging, pembatasan akses, dan risiko data kesehatan.
- Lisensi PanDerm perlu ditinjau bila web akan digunakan di luar demo akademik.
