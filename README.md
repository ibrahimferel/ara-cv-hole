# ARA 7.0 Pothole Segmentation

Solusi ini dibuat untuk kompetisi data science ITS ARA 7.0 dengan tujuan mendeteksi area pothole pada citra jalan hingga tingkat piksel. Masalah utamanya adalah membangun model image segmentation yang mampu membedakan lubang jalan dari permukaan jalan normal pada kondisi visual yang beragam, seperti tekstur jalan yang kompleks, pencahayaan yang tidak konsisten, sudut kamera yang berbeda, dan adanya noise visual.

Model utama yang digunakan pada notebook ini adalah U-Net dengan encoder ResNet34 pretrained. Pendekatan ini dipilih karena cukup kuat untuk segmentasi binary dengan dataset yang relatif kecil, tetapi tetap mampu memanfaatkan fitur visual dari encoder pretrained ImageNet.

## Ringkasan Kompetisi

Pada kompetisi ini, peserta diminta membuat model segmentasi untuk memprediksi mask pothole pada data test. Evaluasi dilakukan menggunakan Dice Coefficient, yaitu metrik yang mengukur tingkat overlap antara mask prediksi dan ground truth.

Semakin tinggi nilai Dice, semakin baik hasil segmentasi model.

## Dataset

Dataset resmi dapat diakses melalui Kaggle:

https://www.kaggle.com/competitions/data-science-ara-7-0/data

Struktur data yang digunakan pada project ini adalah:

- `train/images/` - 498 gambar training
- `train/mask/` - 498 mask ground truth yang berpasangan dengan gambar training
- `test/images/` - 295 gambar test tanpa mask

Catatan penting:

- Dataset eksternal tidak digunakan untuk training maupun inferensi.
- Mask pada training set diproses sebagai binary mask dengan nilai foreground 255 dan background 0.

## Pendekatan Yang Dipakai

Notebook [ara_fix_model.ipynb](ara_fix_model.ipynb) menyusun pipeline berikut:

1. Pengecekan pasangan file gambar dan mask berdasarkan image id.
2. Validasi isi mask untuk memastikan format binary konsisten.
3. Pelatihan segmentasi berbasis patch agar model lebih fokus pada area pothole.
4. Fine-tuning model U-Net dengan encoder ResNet34 pretrained.
5. Validasi memakai Dice Coefficient pada split image-level, bukan patch-level.
6. Inferensi test menggunakan tiling agar inference pada gambar besar lebih stabil.
7. Konversi mask hasil prediksi ke format RLE untuk submission.

### Arsitektur Model

Model yang dipakai adalah U-Net dengan komponen utama berikut:

- Encoder: ResNet34 pretrained dari torchvision
- Decoder: blok upsampling dengan skip connection
- Output head: 1 channel logits untuk binary segmentation
- Output akhir diinterpolasi ke ukuran input patch agar resolusi prediksi sesuai ukuran patch

### Strategi Training

Beberapa keputusan training yang dipakai di notebook:

- Input patch: `512 x 512`
- Split validasi: `15%` berdasarkan image id
- Batch size: `6`
- Optimizer: `AdamW`
- Learning rate: `2e-4`
- Scheduler: `CosineAnnealingLR`
- Loss: kombinasi `BCEWithLogitsLoss` dan `DiceLoss`
- Mixed precision: aktif dengan AMP saat GPU tersedia
- Early stopping: patience `6`

### Strategi Inferensi

Untuk gambar test, notebook memakai inferensi berbasis tile agar prediksi lebih stabil pada citra berukuran besar:

- Tile size: `768`
- Overlap: `0.5`
- Blending: Hann weighting untuk mengurangi artefak di batas tile
- Optional TTA: horizontal flip
- Threshold dipilih dari hasil tuning pada subset validasi

## Isi Notebook

File [ara_fix_model.ipynb](ara_fix_model.ipynb) berisi alur berikut:

- Setup environment dan library
- Scan folder dataset dan pairing image-mask
- Pengecekan unique value pada mask
- Dataset class berbasis patch dan augmentasi
- Definisi model U-Net ResNet34
- Loss, metric, optimizer, scheduler
- Training loop dan validation loop
- Error analysis untuk sampel terbaik dan terburuk
- Inferensi test, threshold tuning, dan RLE encoding

## Struktur Project

```text
ara-cv-hole/
├── ara_fix_model.ipynb
└── README.md
```

Saat menjalankan training atau inferensi, notebook juga akan menghasilkan file tambahan seperti:

- `best_model.pt` - checkpoint model terbaik
- `submission.csv` - file submission final

## Requirements

Notebook menggunakan library berikut:

- `torch`
- `torchvision`
- `opencv-python`
- `albumentations`
- `pandas`
- `numpy`
- `matplotlib`
- `tqdm`

Jika menjalankan notebook dari awal, pastikan dataset sudah tersedia pada folder yang sesuai dengan path di notebook.

## Cara Menjalankan

1. Download dataset kompetisi dari Kaggle dan letakkan sesuai struktur folder yang dipakai notebook.
2. Buka [ara_fix_model.ipynb](ara_fix_model.ipynb).
3. Jalankan cell dari atas ke bawah untuk memastikan preprocessing, training, dan inferensi berjalan berurutan.
4. Pastikan checkpoint terbaik tersimpan sebagai `best_model.pt`.
5. Jalankan bagian inferensi untuk menghasilkan `submission.csv`.

## Format Output

Notebook menghasilkan submission dengan kolom:

- `ImageId`
- `rle`

Mask prediksi dikodekan menggunakan Run Length Encoding agar sesuai dengan format kompetisi.

## Catatan Teknis

- Training dilakukan secara patch-based agar model lebih sensitif pada area pothole yang kecil dan tidak merata.
- Validasi dilakukan per image, bukan per patch, supaya evaluasi lebih mendekati perilaku pada data test.
- Jika sample submission kompetisi menggunakan nama kolom yang berbeda, sesuaikan bagian akhir notebook sebelum mengirim file.

## Referensi

- Kompetisi ARA 7.0 Data Science: https://www.kaggle.com/competitions/data-science-ara-7-0/data
- Notebook solusi: [ara_fix_model.ipynb](ara_fix_model.ipynb)