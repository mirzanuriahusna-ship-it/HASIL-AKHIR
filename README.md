# HASIL-AKHIR

# Replication and Systematic Hyperparameter Tuning of CNN-LSTM with Genetic Algorithm for Residential Electricity Consumption Forecasting

## Identitas Penelitian

**Tugas Besar Pembelajaran Mendalam**

School of Electrical Engineering, Telkom University

**Kelompok 2:**

| Nama | NIM |
|---|---|
| Mirza Nuria Husna | 201012610028 |
| Ichlasul Amalia Firdaus | 201012610035 |
| Taufiq Royani | 201012610046 |

**Notebook:** [HASIL AKHIR.ipynb](./HASIL%20AKHIR.ipynb)

---

## 1. Research Overview

Penelitian ini bertujuan untuk mereplikasi dan mengembangkan model Convolutional Neural Network–Long Short-Term Memory (CNN-LSTM) yang diusulkan oleh Kim dan Cho (2019) untuk prediksi konsumsi listrik rumah tangga.

Karena keterbatasan sumber daya komputasi, penelitian menggunakan subset dari dataset Individual Household Electric Power Consumption (IHEPC). Model menggunakan data historis selama 60 menit untuk memprediksi Global Active Power selama 60 menit berikutnya.

Pengembangan pertama dilakukan dengan menambahkan Genetic Algorithm (GA) untuk menentukan konfigurasi hyperparameter CNN-LSTM secara otomatis. Namun, hasil optimasi awal menunjukkan peningkatan akurasi yang terbatas.

Oleh karena itu, dilakukan investigasi dan tuning sistematis terhadap strategi sampling, optimizer, learning rate, batch size, loss function, regularisasi, early stopping, serta arsitektur CNN-LSTM. Hasil investigasi tersebut digunakan untuk mendefinisikan ulang ruang pencarian GA sebelum dilakukan evaluasi akhir.

### Research Objectives

- Mereplikasi arsitektur CNN-LSTM dari penelitian Kim dan Cho (2019).
- Mengevaluasi performa CNN-LSTM pada kondisi keterbatasan dataset dan sumber daya komputasi.
- Mengimplementasikan Genetic Algorithm untuk optimasi hyperparameter.
- Menginvestigasi pengaruh konfigurasi dataset, pelatihan, dan arsitektur terhadap performa prediksi.
- Mendefinisikan ulang ruang pencarian GA berdasarkan hasil tuning sistematis.
- Membandingkan performa prediksi, kompleksitas model, dan efisiensi komputasi.

### Research Workflow

```text
Original Paper Kim & Cho (2019)
               |
               v
Dataset Preparation and Sampling
               |
               v
CNN-LSTM Replication
               |
               v
Initial Genetic Algorithm Optimization
               |
               v
Experimental Audit and Problem Identification
               |
               v
Systematic Experimental Tuning (E2-E7)
               |
               v
Refined Genetic Algorithm Search (E8)
               |
               v
Final Model Evaluation (E9)
               |
               v
Performance Comparison and Statistical Analysis
               |
               v
Research Findings and Conclusion
```

---

## 2. Original Reference Paper

Penelitian ini mengacu pada jurnal berikut:

> T. Y. Kim and S. B. Cho, "Predicting residential energy consumption using CNN-LSTM neural networks," Energy, vol. 182, pp. 72–81, 2019.

DOI: https://doi.org/10.1016/j.energy.2019.05.230

### 2.1 Original Paper vs Replication

| Characteristic | Original Paper | Replication |
|---|---|---|
| Dataset | IHEPC | IHEPC |
| Raw observations | 2,075,259 | 2,075,259 |
| Missing observations | 25,979 | 25,979 |
| Cleaned observations | 2,049,280 | 2,049,280 |
| Dataset subset | Tidak dilaporkan | 9,731 |
| Dataset utilization | Tidak dilaporkan menggunakan subset | 0.47485% |
| Temporal resolution | Minute, hour, day, week | Minute |
| Input sequence | 60 menit | 60 menit |
| Prediction horizon | 60 menit | 60 menit |
| Input features | 10 | 10 |
| CNN layers | 2 | 2 |
| LSTM layers | 1 | 1 |
| CNN filters | 64, 64 | 64, 64 |
| LSTM units | 64 | 64 |
| Trainable parameters | 192,988 | 192,988 |
| Cross-validation | 10-fold | 10-fold GroupKFold |
| Hyperparameter optimization | Tidak menggunakan GA | Fixed configuration |

Pemilihan Adam, learning rate 0.001, batch size 512, dan MSE sebagai training loss pada replikasi merupakan konfigurasi implementasi lokal. Rincian tersebut tidak diklaim sebagai konfigurasi CNN-LSTM yang secara eksplisit dilaporkan dalam paper original.

### 2.2 Original Paper Performance

Paper Kim dan Cho mengevaluasi model CNN-LSTM pada empat resolusi temporal.

| Temporal Resolution | MSE | RMSE | MAE | MAPE (%) |
|---|---:|---:|---:|---:|
| Minute | 0.3738 | 0.6114 | 0.3493 | 34.84 |
| Hour | 0.3549 | 0.5957 | 0.3317 | 32.83 |
| Day | 0.1037 | 0.3221 | 0.2569 | 31.83 |
| Week | 0.0952 | 0.3085 | 0.2382 | 31.84 |

Penelitian ini difokuskan pada resolusi menit karena keterbatasan cakupan temporal subset yang digunakan.

Hasil paper original digunakan sebagai pembanding eksternal. Perbedaan ukuran dataset dan protokol evaluasi membatasi perbandingan performa secara langsung.

---

## 3. Dataset and Preprocessing

### 3.1 Dataset Source

Dataset yang digunakan adalah Individual Household Electric Power Consumption (IHEPC) dari UCI Machine Learning Repository.

- Dataset: Individual Household Electric Power Consumption
- Source: UCI Machine Learning Repository
- Location: Sceaux, France
- Period: December 2006 – November 2010
- Resolution: One minute
- Forecasting target: Global Active Power (kW)

Dataset URL:

https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

Dataset DOI:

https://doi.org/10.24432/C58K54

Nama file dataset:

```text
household_power_consumption.txt
```

### 3.2 Dataset Characteristics

| Characteristic | Value |
|---|---:|
| Raw observations | 2,075,259 |
| Missing observations | 25,979 |
| Cleaned observations | 2,049,280 |
| Target sampling ratio | 0.48% |
| Target observations | 9,837 |
| Actual sampled observations | 9,731 |
| Actual sampling ratio | 0.47485% |
| Temporal blocks | 47 |
| Valid sliding windows | 4,138 |
| Input features | 10 |
| Input sequence | 60 minutes |
| Prediction horizon | 60 minutes |
| Sliding window stride | 1 minute |
| Random seed | 42 |

### 3.3 Data Sampling

Pengambilan subset dilakukan menggunakan proportionate stratified temporal block sampling berdasarkan bulan.

Metode ini digunakan untuk mempertahankan sebagian cakupan temporal dataset dengan tetap menyesuaikan keterbatasan komputasi.

Setiap blok temporal harus memiliki minimum 120 observasi kontinu untuk membentuk satu pasangan input dan output.

Alokasi Desember 2006 hanya menghasilkan 106 observasi, sehingga tidak memenuhi panjang minimum blok dan tidak disertakan dalam subset.

Dengan demikian, jumlah observasi aktual menjadi:

```text
9,837 - 106 = 9,731 observations
```

Jumlah sliding windows pada satu blok dihitung menggunakan:

```text
W = max(0, L - (Input_Length + Output_Length) + 1)
```

Dengan 47 blok temporal:

```text
Total windows = 9,731 - (119 × 47)
              = 4,138 windows
```

Sliding window tidak diperbolehkan melintasi batas blok temporal atau diskontinuitas waktu.

### 3.4 Feature Engineering

Model menggunakan sepuluh fitur masukan berikut:

| No. | Feature | Description | Unit |
|---:|---|---|---|
| 1 | Month | Bulan pengukuran | 1–12 |
| 2 | Date | Hari dalam bulan | 1–31 |
| 3 | Time | Menit sejak tengah malam | 0–1439 |
| 4 | Global Active Power | Total daya aktif | kW |
| 5 | Global Reactive Power | Total daya reaktif | kW |
| 6 | Voltage | Tegangan listrik | V |
| 7 | Global Intensity | Arus listrik | A |
| 8 | Sub Metering 1 | Konsumsi energi dapur | Wh |
| 9 | Sub Metering 2 | Konsumsi energi ruang utilitas | Wh |
| 10 | Sub Metering 3 | Konsumsi pemanas air dan AC | Wh |

Global Active Power digunakan sebagai target prediksi.

### 3.5 Data Normalization

Normalisasi dilakukan menggunakan MinMaxScaler.

```text
X_normalized = (X - X_min) / (X_max - X_min)
```

Scaler hanya di-fit menggunakan data training pada masing-masing fold untuk menghindari data leakage.

Prediksi dan target dikembalikan ke skala asli sebelum perhitungan MSE, RMSE, MAE, dan MAPE.

### 3.6 Input and Output Shape

```text
Input sequence : (N, 60, 10)
CNN input      : (N, 60, 10, 1)
Output         : (N, 60)
```

Model menerima 60 menit data historis dengan 10 fitur untuk menghasilkan prediksi Global Active Power selama 60 menit berikutnya.

---

## 4. Training, Validation, and Testing

### 4.1 Cross-Validation Strategy

Penelitian menggunakan 10-fold GroupKFold Cross-Validation dengan blok temporal sebagai kelompok data.

Pada tahap pencarian hyperparameter, outer training set dibagi kembali menggunakan GroupShuffleSplit dengan target validation ratio sebesar 20% dari kelompok outer training.

```text
Dataset Subset
9,731 observations
47 temporal blocks
        |
        +-------------------------------+
        |                               |
 Outer Training                    Outer Testing
      90%                               10%
        |
        +---------------+
        |               |
 Inner Training    Inner Validation
      80%               20%
        |               |
 72% total data    18% total data
```

### 4.2 Data Splitting Ratio

| Data Split | Nominal Ratio | Actual Observations (Initial GA S0) |
|---|---:|---:|
| Training | 72% | 70.9958% |
| Validation | 18% | 19.0042% |
| Testing | 10% | 10.0000% |
| Total | 100% | 100% |

### 4.3 Actual Data Distribution

| Measurement Basis | Training (%) | Validation (%) | Testing (%) |
|---|---:|---:|---:|
| Observations | 70.9958 | 19.0042 | 10.0000 |
| Sliding windows | 71.1914 | 18.8086 | 10.0000 |
| Temporal blocks | 70.8511 | 19.1489 | 10.0000 |

Perbedaan antara rasio nominal dan aktual disebabkan oleh variasi jumlah observasi dalam setiap blok temporal.

Persentase aktual tersebut merupakan rata-rata sepuluh fold pada GA pertama dengan sampling S0, bukan rasio tetap setiap fold atau seluruh skenario sampling.

### 4.4 Final Training

Setelah hyperparameter ditentukan melalui inner validation, model dilatih ulang menggunakan seluruh outer training set.

| Stage | Training | Validation | Testing |
|---|---:|---:|---:|
| Initial replication | 90% | — | 10% |
| Hyperparameter search | 72% | 18% | 10% |
| Final training | 90% | — | 10% |

Data testing tidak digunakan untuk memperbarui bobot model saat training.

Namun, penggunaan kembali partisi cross-validation sepanjang pengembangan E0–E9 menyebabkan evaluasi akhir bersifat eksploratif dan bukan independent holdout evaluation.

---

## 5. CNN-LSTM Model Architecture

Arsitektur CNN-LSTM menggabungkan kemampuan CNN dalam mengekstraksi hubungan antarfitur dan LSTM dalam mempelajari dependensi temporal.

### 5.1 Model Architecture Comparison

| Layer | Original | Replica | E9.0 Reference | E9.1 Final Proposed |
|---|---|---|---|---|
| Input | 60 × 10 | 60 × 10 | 60 × 10 | 60 × 10 |
| Conv2D 1 | 64 | 64 | 64 | 96 |
| Kernel size | 2 × 1 | 2 × 1 | 2 × 1 | 2 × 1 |
| Activation | ReLU | ReLU | ReLU | ReLU |
| MaxPooling 1 | 2 × 1 | 2 × 1 | 2 × 1 | 2 × 1 |
| Conv2D 2 | 64 | 64 | 64 | 96 |
| Kernel size | 2 × 1 | 2 × 1 | 2 × 1 | 2 × 1 |
| Activation | ReLU | ReLU | ReLU | ReLU |
| MaxPooling 2 | 2 × 1 | 2 × 1 | 2 × 1 | 2 × 1 |
| TimeDistributed Flatten | Yes | Yes | Yes | Yes |
| LSTM units | 64 | 64 | 64 | 64 |
| LSTM activation | tanh | tanh | tanh | tanh |
| Dense 1 | 32 | 32 | 32 | 32 |
| Output Dense | 60 | 60 | 60 | 60 |
| Trainable parameters | 192,988 | 192,988 | 192,988 | 285,276 |

### 5.2 Final Hyperparameter Configuration

| Hyperparameter | Replica | E9.0 Reference | E9.1 Final Proposed |
|---|---|---|---|
| Sampling | S0 | S0 | S0 |
| CNN filters 1 | 64 | 64 | 96 |
| CNN filters 2 | 64 | 64 | 96 |
| LSTM units | 64 | 64 | 64 |
| Dense units | 32 | 32 | 32 |
| Optimizer | Adam | RMSprop | RMSprop |
| Learning rate | 0.001 | 0.0005 | 0.0005 |
| Batch size | 512 | 512 | 512 |
| Loss function | MSE | MAE | MAE |
| L2 regularization | No | No | No |
| Early stopping during validation | No | No | Yes |
| Patience | — | — | 15 |
| Maximum epochs | 100 | 100 | 100 |
| Mean final training epochs | 100 | 100 | 61.1 |
| Random seed | 42 | 42 | 42 |
| Trainable parameters | 192,988 | 192,988 | 285,276 |

E9.0 merupakan model pembanding hasil tuning sistematis yang mengacu pada konfigurasi E5.

E9.1 merupakan model usulan akhir yang dipertahankan melalui seleksi refined GA pada E8. Early stopping digunakan pada validasi untuk menentukan jumlah epoch pelatihan ulang, bukan untuk memonitor data outer test.

---

## 6. Genetic Algorithm Optimization

### 6.1 Initial Genetic Algorithm

Pada modifikasi pertama, Genetic Algorithm digunakan untuk mengoptimalkan enam hyperparameter CNN-LSTM.

Chromosome representation:

```text
Chromosome = [F1, F2, LSTM, Dense, LR, Batch_Size]
```

| Hyperparameter | Search Space |
|---|---|
| CNN filters 1 | 16, 32, 64 |
| CNN filters 2 | 16, 32, 64 |
| LSTM units | 16, 32, 64 |
| Dense units | 16, 32, 64 |
| Learning rate | 0.0001, 0.0005, 0.001, 0.005 |
| Batch size | 64, 128, 256, 512 |

Total search space:

```text
3 × 3 × 3 × 3 × 4 × 4 = 1,296 combinations
```

Rata-rata kandidat unik yang dievaluasi adalah 22.6 kandidat per fold atau sekitar 1.74% dari keseluruhan ruang pencarian.

### 6.2 Refined Genetic Algorithm (E8)

Setelah dilakukan tuning sistematis, ruang pencarian GA didefinisikan ulang menjadi lima hyperparameter.

Chromosome representation:

```text
Chromosome = [CNN_Filters, LSTM_Units, LR, Loss, Early_Stopping]
```

| Hyperparameter | Search Space |
|---|---|
| CNN filters (shared) | 32, 64, 96 |
| LSTM units | 32, 64, 96 |
| Learning rate | 0.0005, 0.001 |
| Loss function | MSE, MAE |
| Early stopping | True, False |

Total search space:

```text
3 × 3 × 2 × 2 × 2 = 72 combinations
```

Pengurangan jumlah kombinasi potensial:

```text
Reduction = (1,296 - 72) / 1,296 × 100%
          = 94.44%
```

Pengurangan ruang pencarian ini tidak secara langsung menunjukkan penghematan total waktu komputasi karena prosedur dan anggaran evaluasi kandidat ikut berubah.

### 6.3 GA Configuration Comparison

| Configuration | Initial GA | Refined GA |
|---|---|---|
| Number of genes | 6 | 5 |
| Search space | 1,296 | 72 |
| Population size | 6 | 6 |
| Search budget | 5 generations/fold | 12 candidate evaluations/configuration |
| Selection method | Tournament | Tournament |
| Tournament size | 3 | 3 |
| Crossover method | Single-point | Single-point |
| Crossover probability | 0.8 | 0.8 |
| Mutation rate | 0.20 | 0.15 and 0.45 |
| Optimizer | Adam | RMSprop |
| Fitness function | Validation MSE | Mean validation MSE |
| Fitness training epochs | 20 | Maximum 100 |
| Batch size | GA-optimized | 512 |
| Dense units | GA-optimized | 32 |
| Early stopping | No | Optional |
| Random seed | 42 | 42 |

Refined GA menggunakan screening pada fold 1, 4, 7, dan 10, dilanjutkan dengan full validation menggunakan sepuluh fold.

---

## 7. Systematic Experimental Tuning

### 7.1 Experimental Stages

| Experiment | Objective | Variables |
|---|---|---|
| E0 | Experimental audit | Data integrity and persistence baseline |
| E0.1 | Reproducibility audit | Result consistency |
| E2 | Temporal sampling | S0, S1, S2, S3 |
| E3 | Optimizer comparison | Adam, AdamW, RMSprop, Nadam |
| E4 | Learning rate and batch size | 3 learning rates × 2 batch sizes |
| E5 | Loss function comparison | MSE, MAE, Huber, Scaled LogCosh |
| E6 | Regularization | L2 and early stopping |
| E7 | Architecture tuning | CNN filters and LSTM units |
| E8 | Refined GA optimization | Search space and mutation rate |
| E9 | Final evaluation | E9.0 Reference vs E9.1 Proposed |

Tidak terdapat eksperimen tersendiri dengan label E1 pada notebook akhir.

### 7.2 Sampling Strategy (E2)

| Scenario | Target Temporal Blocks | Validation MSE |
|---|---:|---:|
| S0 | 47 | **0.955603** |
| S1 | 30 | 1.265429 |
| S2 | 20 | 1.047849 |
| S3 | 15 | 1.240661 |

S0 dipertahankan karena menghasilkan rata-rata validation MSE terendah.

### 7.3 Optimizer Comparison (E3)

| Optimizer | Validation MSE |
|---|---:|
| Adam | 0.968277 |
| AdamW | 0.960300 |
| RMSprop | **0.553429** |
| Nadam | 0.933487 |

Selected optimizer: RMSprop.

### 7.4 Learning Rate and Batch Size (E4)

| Scenario | Learning Rate | Batch Size | Validation MSE |
|---|---:|---:|---:|
| E4.0 | 0.001 | 512 | 0.551702 |
| E4.1 | 0.0005 | 512 | **0.532733** |
| E4.2 | 0.002 | 512 | 0.569145 |
| E4.3 | 0.001 | 256 | 0.605606 |
| E4.4 | 0.0005 | 256 | 0.571097 |
| E4.5 | 0.002 | 256 | 0.714115 |

Selected fixed configuration for E5:

```text
Learning rate = 0.0005
Batch size    = 512
```

### 7.5 Loss Function Comparison (E5)

| Loss Function | Validation MSE |
|---|---:|
| MSE | 0.532868 |
| MAE | **0.507071** |
| Huber | 0.521162 |
| Scaled LogCosh | 0.521693 |

Selected loss function: MAE.

### 7.6 Regularization and Early Stopping (E6)

| Scenario | Method | Validation MSE |
|---|---|---:|
| E6.0 | Baseline | 0.508774 |
| E6.1 | L2 | 0.516411 |
| E6.2 | Early Stopping | **0.508717** |
| E6.3 | L2 + Early Stopping | 0.510437 |

Early stopping mengurangi jumlah epoch dan waktu pelatihan, tetapi tidak meningkatkan MSE pada outer test.

### 7.7 Architecture Tuning (E7)

Tujuh konfigurasi arsitektur diuji dengan memvariasikan jumlah CNN filters dan LSTM units.

Konfigurasi terpilih berdasarkan mean inner validation MSE adalah E7.4.

| Parameter | E7.0 Baseline | E7.4 Selected |
|---|---:|---:|
| CNN filters 1 | 64 | 96 |
| CNN filters 2 | 64 | 96 |
| LSTM units | 64 | 64 |
| Dense units | 32 | 32 |
| Trainable parameters | 192,988 | 285,276 |
| Validation MSE | 0.509868 | **0.492558** |
| Outer test MSE | **0.471743** | 0.477065 |

### 7.8 Refined GA Results (E8)

| GA Configuration | Mutation Rate | Screening MSE | Full Validation MSE |
|---|---:|---:|---:|
| GA-1 | 0.15 | 0.428052 | 0.505130 |
| GA-2 | 0.45 | 0.429192 | 0.509052 |

Hasil konfirmasi kandidat menggunakan sepuluh fold:

| Candidate | Full Validation MSE |
|---|---:|
| F96_U64_LR0.0005_MAE_ES1 | **0.501892** |
| F64_U64_LR0.0010_MAE_ES0 | 0.505130 |
| F64_U64_LR0.0005_MAE_ES0 | 0.509052 |
| F64_U64_LR0.0005_MAE_ES1 | 0.512158 |

Final retained chromosome:

```text
CNN Filters    = 96
LSTM Units     = 64
Learning Rate  = 0.0005
Loss Function  = MAE
Early Stopping = True
```

Kandidat terbaik tersebut merupakan konfigurasi referensi E7 yang sudah dimasukkan dalam populasi awal. Refined GA tidak menemukan kandidat baru yang mengungguli referensi tersebut.

---

## 8. Research Results

### 8.1 Overall Inner Validation Results

| Experiment | Baseline MSE | Selected MSE | Selected Configuration |
|---|---:|---:|---|
| E2 | 0.955603 | 0.955603 | S0 |
| E3 | 0.968277 | 0.553429 | RMSprop |
| E4 | 0.551702 | 0.532733 | LR 0.0005, Batch 512 |
| E5 | 0.532868 | 0.507071 | MAE |
| E6 | 0.508774 | 0.508717 | Early Stopping |
| E7 | 0.509868 | 0.492558 | E7.4 |
| E8 | 0.501892 | 0.501892 | E7 Reference |

### 8.2 Overall Outer Test Results

| Experiment | Baseline MSE | Selected MSE | Improvement (%) |
|---|---:|---:|---:|
| E2 | 0.868923 | 1.378895 | -58.69 |
| E3 | 0.893803 | 0.490232 | +45.15 |
| E4 | 0.494187 | 0.557311 | -12.77 |
| E5 | 0.496296 | 0.464069 | +6.49 |
| E6 | 0.464397 | 0.470156 | -1.24 |
| E7 | 0.471743 | 0.477065 | -1.13 |
| E9 | 0.464047 | 0.481006 | -3.65 |

Positive improvement menunjukkan penurunan error, sedangkan negative improvement menunjukkan peningkatan error.

Pada E2 dan E4, selected outer test merupakan hasil strategi adaptif per fold, bukan hasil satu konfigurasi tetap pada seluruh fold.

E8 tidak dimasukkan dalam tabel outer test karena hanya melakukan seleksi berdasarkan inner validation.

### 8.3 Overall Predictive Performance and Model Complexity

| Model | MSE (kW²) | RMSE (kW) | MAE (kW) | MAPE (%) | Trainable Parameters |
|---|---:|---:|---:|---:|---:|
| Original Paper | 0.373800 | 0.611400 | 0.349300 | 34.84 | 192,988 |
| Persistence Baseline (E0) | 0.599954 | 0.750283 | 0.425368 | 58.14 | — |
| CNN-LSTM Replica | 0.864713 | 0.910204 | 0.649699 | 111.19 | 192,988 |
| Initial GA-CNN-LSTM | 0.848619 | 0.874430 | 0.616281 | 97.62 | 57,871.2 |
| E9.0 Systematically Tuned Reference | **0.464047** | **0.663629** | **0.407633** | **59.94** | 192,988 |
| E9.1 Final Proposed CNN-LSTM | 0.481006 | 0.677096 | 0.415934 | 62.21 | 285,276 |

**Notes:**

- Original Paper merupakan hasil penelitian Kim dan Cho.
- Persistence merupakan baseline prediksi sederhana yang menggunakan nilai observasi terakhir untuk seluruh horizon prediksi.
- Replica merupakan hasil replikasi CNN-LSTM yang digunakan dalam audit E0.
- Initial GA-CNN-LSTM merupakan hasil modifikasi pertama menggunakan GA.
- E9.0 merupakan model pembanding hasil tuning sistematis.
- E9.1 merupakan model usulan akhir penelitian.
- Jumlah parameter Initial GA merupakan rata-rata dari sepuluh konfigurasi model.
- Nilai bold menunjukkan error terendah di antara model CNN-LSTM lokal dalam tabel.
- Persistence memiliki MAPE lokal lebih rendah daripada kedua model E9.
- Hasil paper original merupakan pembanding eksternal karena kondisi dataset dan evaluasi berbeda.

### 8.4 Final Proposed Model Improvement

Perbandingan E9.1 terhadap hasil replikasi:

| Metric | Replica | Final Proposed E9.1 | Error Reduction |
|---|---:|---:|---:|
| MSE | 0.864713 | 0.481006 | 44.37% |
| RMSE | 0.910204 | 0.677096 | 25.61% |
| MAE | 0.649699 | 0.415934 | 35.98% |
| MAPE | 111.19% | 62.21% | 44.05% |

Perbandingan tersebut bersifat deskriptif dan mencerminkan keseluruhan proses pengembangan, bukan kontribusi GA secara terpisah.

### 8.5 Computational Efficiency

| Indicator | E9.0 Reference | E9.1 Final Proposed |
|---|---:|---:|
| Trainable parameters | 192,988 | 285,276 |
| Mean final training epochs | 100 | 61.1 |
| Mean training time (seconds/fold) | 26.305003 | 23.549036 |
| Mean inference time (seconds/fold) | 0.317777 | 0.338619 |
| MSE standard deviation | 0.218879 | 0.217983 |

Dibandingkan dengan E9.0, E9.1 menghasilkan:

- Penambahan trainable parameters sebesar 47.82%.
- Pengurangan rata-rata epoch sebesar 38.90%.
- Pengurangan waktu final training sebesar 10.48%.

Waktu tersebut tidak mencakup seluruh proses pencarian GA dan preprocessing.

### 8.6 Statistical Significance

| Metric | Paired t-test p-value | Wilcoxon p-value |
|---|---:|---:|
| MSE | 0.143607 | 0.160156 |
| RMSE | 0.143938 | 0.193359 |
| MAE | 0.307341 | 0.492188 |
| MAPE | 0.443367 | 0.431641 |

Significance level:

```text
Alpha = 0.05
```

MSE statistical summary:

| Indicator | Value |
|---|---:|
| Mean paired difference (reference - proposed) | -0.016958 |
| MSE improvement | -3.65% |
| Improved folds | 3/10 |
| Worsened folds | 7/10 |
| Cohen's dz | -0.506615 |
| 95% Confidence Interval | [-0.040904, 0.006987] |

Seluruh p-value lebih besar dari 0.05. Dengan demikian, tidak terdapat bukti statistik yang cukup untuk menyatakan adanya perbedaan performa yang signifikan antara E9.0 dan E9.1.

Hasil tersebut tidak membuktikan kedua model ekuivalen. Interpretasi statistik juga perlu mempertimbangkan dependensi antar-fold.

---

## 9. Evaluation Metrics

Evaluasi model menggunakan empat metrik utama.

### Mean Squared Error (MSE)

```text
MSE = mean((actual - predicted)^2)
```

### Root Mean Squared Error (RMSE)

```text
RMSE = sqrt(MSE)
```

### Mean Absolute Error (MAE)

```text
MAE = mean(abs(actual - predicted))
```

### Mean Absolute Percentage Error (MAPE)

```text
MAPE = 100 × mean(abs((actual - predicted) / actual))
```

MAPE dihitung dengan mengecualikan target yang bernilai tepat nol.

Seluruh metrik dihitung setelah inverse normalization sehingga prediksi berada pada skala konsumsi listrik asli.

Hasil akhir merupakan rata-rata metrik sepuluh fold. Oleh karena itu, mean RMSE tidak selalu sama dengan akar mean MSE.

---

## 10. Software and Library Requirements

### 10.1 Computational Environment

| Component | Specification |
|---|---|
| Programming language | Python |
| Development environment | Google Colaboratory |
| Operating environment | Linux x86_64 |
| Hardware accelerator | GPU (T4 pada metadata notebook) |
| Deep learning framework | TensorFlow / Keras |
| Notebook format | Jupyter Notebook (.ipynb) |

### 10.2 Library Versions

Versi berikut berasal dari output pemeriksaan lingkungan pada notebook HASIL AKHIR.ipynb.

| Library | Recorded Version | Function |
|---|---|---|
| Python | 3.13.18 | Programming language |
| TensorFlow | 2.22.0 | Deep learning framework |
| Keras | 3.15.1 | Model construction |
| NumPy | 2.4.6 | Numerical computation |
| pandas | 2.2.3 | Data processing |
| scikit-learn | 1.6.1 | Preprocessing and cross-validation |
| SciPy | 1.16.3 | Statistical analysis |
| statsmodels | 0.15.0 | Time-series utilities |
| Matplotlib | 3.10.0 | Visualization |
| joblib | 1.6.0 | Checkpoint management |
| PyYAML | 6.0.5 | Environment dependency |
| Jedi | 0.20.2 | Notebook dependency |
| seaborn | Not recorded | Visualization |
| IPython | Not recorded | Interactive notebook |

### 10.3 Library Installation

Apabila library belum tersedia pada Google Colab, jalankan:

```python
%pip install numpy pandas matplotlib scipy statsmodels scikit-learn tensorflow keras joblib pyyaml seaborn jedi
%pip check
```

Perintah tersebut memasang versi yang kompatibel dengan runtime saat digunakan dan tidak menjamin kesamaan dengan versi historis.

Restart runtime apabila diperlukan setelah instalasi.

---

## 11. Repository Structure

Struktur repository yang disarankan:

```text
CNN-LSTM-Replication/
|
|-- README.md
|-- HASIL AKHIR.ipynb
|
|-- results/
|   |-- E0_Experimental_Audit/
|   |-- E2_Sampling_Validation_v1/
|   |-- E3_Optimizer_Comparison/
|   |-- E4_LR_Batch_Comparison/
|   |-- E5_Loss_Function_Comparison/
|   |-- E6_Regularization_EarlyStopping/
|   |-- E7_Architecture_Tuning/
|   |-- E8_GA_Optimization/
|   |-- E9_Final_Proposed_Method/
|       |-- Models/
|       |-- Predictions/
|       |-- Checkpoints/
|       |-- Visualization/
|       |-- E9_All_Results.csv
|       |-- E9_Final_Performance_Summary.csv
|       |-- E9_Paired_Fold_Comparison.csv
|       |-- E9_Horizon_Performance.csv
|       |-- E9_Pooled_Performance.csv
|       |-- E9_Final_Report.json
|
|-- documents/
    |-- Research_Report_English.docx
    |-- Research_Report_Indonesia.docx
    |-- Eksperimen - Validasi dan bukti.docx
    |-- Modifikasi pertama GA - Validasi dan bukti.docx
```

Nama dan struktur folder repository dapat disesuaikan dengan file yang diunggah.

Hasil eksperimen dapat disimpan sebagai folder yang telah diekstrak atau arsip ZIP.

---

## 12. How to Run

### Step 1 — Open Google Colab

Buka:

https://colab.research.google.com/

Upload notebook:

```text
HASIL AKHIR.ipynb
```

### Step 2 — Configure Runtime

Pilih:

```text
Runtime > Change runtime type > GPU
```

GPU direkomendasikan untuk proses training CNN-LSTM dan Genetic Algorithm.

### Step 3 — Download Dataset

Unduh dataset IHEPC dari UCI Machine Learning Repository.

Ekstrak dan upload file:

```text
household_power_consumption.txt
```

### Step 4 — Mount Google Drive

```python
from google.colab import drive

drive.mount('/content/drive')
```

### Step 5 — Prepare Experiment Directories

Notebook menggunakan direktori penyimpanan berikut:

```text
/content/drive/MyDrive/CNN_LSTM_Replication/
```

Hasil eksperimen E0–E9 disimpan dalam:

```text
/content/drive/MyDrive/CNN_LSTM_Replication/
GA_CNN_LSTM/Final_Training/
```

Ekstrak arsip hasil eksperimen sehingga masing-masing folder E0–E9 berada langsung di dalam Final_Training.

Gunakan folder terpisah untuk training baru agar hasil eksperimen lama tidak tertimpa.

### Step 6 — Execute Notebook

Jalankan cell berdasarkan urutan tahap penelitian.

| Cell Index (zero-based) | Description |
|---|---|
| 0–8 | Environment configuration |
| 9–42 | Dataset preparation and preprocessing |
| 43–54 | Cross-validation and sliding windows |
| 55–84 | Machine learning and CNN-LSTM replication |
| 85–97 | Checkpoint and visualization |
| 98–144 | Initial Genetic Algorithm |
| 145–146 | E0 and E0.1 |
| 147–150 | E2 Sampling Strategy |
| 151–154 | E3 Optimizer Comparison |
| 155–156 | E4 Learning Rate and Batch Size |
| 157–158 | E5 Loss Function |
| 159–160 | E6 Regularization |
| 161–173 | E7 Architecture Tuning |
| 174–175 | E8 Genetic Algorithm |
| 176–179 | E9 Final Evaluation and Verification |
| 180–181 | Overall Experiment Audit |
| 182 | Empty cell |

Indeks cell dihitung mulai dari 0. Nomor komentar CELL di dalam notebook dapat berbeda dari indeks tersebut.

### Step 7 — Verify Experimental Results

Periksa file utama berikut:

```text
E9_All_Results.csv
E9_Final_Performance_Summary.csv
E9_Paired_Fold_Comparison.csv
E9_Final_Report.json
```

Hasil E9 terdiri dari:

```text
E9.0 Reference      : 10 folds
E9.1 Final Proposed : 10 folds
Total               : 20 trained models
```

### Independent Result Verification

Hasil akhir juga dapat diperiksa ulang tanpa training tambahan melalui file prediksi yang tersimpan dalam arsip ZIP E9.

Upload satu arsip E9 ke direktori kerja Colab, kemudian jalankan:

```python
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import pandas as pd

archives = list(Path.cwd().glob(
    "E9_Final_Proposed_Method-*.zip"
))

assert len(archives) == 1, "Upload tepat satu arsip E9."

base = "E9_Final_Proposed_Method/"
records = []

with ZipFile(archives[0]) as z:

    saved = pd.read_csv(
        z.open(base + "E9_All_Results.csv")
    )

    assert len(saved) == 20
    assert not saved.duplicated(["Scenario", "Fold"]).any()

    for fold in range(1, 11):

        actual_pair = []
        starts_pair = []

        for scenario in ["E9.0", "E9.1"]:

            path = (
                f"{base}Predictions/"
                f"{scenario}_Fold_{fold:02d}.npz"
            )

            with np.load(
                BytesIO(z.read(path)),
                allow_pickle=False
            ) as data:

                actual = data["Actual"].astype("float64")
                predicted = data["Predicted"].astype("float64")
                starts = data["Window_Start"].copy()

            assert actual.shape == predicted.shape
            assert actual.ndim == 2
            assert actual.shape[1] == 60
            assert np.isfinite(actual).all()
            assert np.isfinite(predicted).all()

            error = actual - predicted
            nonzero = actual != 0

            assert nonzero.any()

            mse = np.mean(error ** 2)

            result = {
                "MSE": mse,
                "RMSE": np.sqrt(mse),
                "MAE": np.mean(np.abs(error)),
                "MAPE": 100 * np.mean(
                    np.abs(error[nonzero] / actual[nonzero])
                )
            }

            reference = saved.loc[
                (saved["Scenario"] == scenario)
                & (saved["Fold"] == fold)
            ].iloc[0]

            assert len(actual) == int(reference["Test_Windows"])

            for metric, value in result.items():

                assert np.isclose(
                    value,
                    reference[metric],
                    rtol=1e-6,
                    atol=1e-6
                ), (scenario, fold, metric)

            actual_pair.append(actual)
            starts_pair.append(starts)

            records.append({
                "Scenario": scenario,
                "Fold": fold,
                **result
            })

        assert np.array_equal(
            actual_pair[0], actual_pair[1]
        )

        assert np.array_equal(
            starts_pair[0], starts_pair[1]
        )

verified = pd.DataFrame(records)

print("Verification: 20/20 PASSED")

print(
    verified.groupby("Scenario")[
        ["MSE", "RMSE", "MAE", "MAPE"]
    ].mean().round(6)
)
```

Expected results:

| Scenario | MSE | RMSE | MAE | MAPE |
|---|---:|---:|---:|---:|
| E9.0 | 0.464047 | 0.663629 | 0.407633 | 59.937921 |
| E9.1 | 0.481006 | 0.677096 | 0.415934 | 62.213434 |

### Reproducibility Notes

Notebook akhir merupakan dokumentasi penelitian, eksperimen, dan pemulihan hasil yang telah dilakukan.

Beberapa tahap bergantung pada checkpoint dan variabel runtime sebelumnya, terutama pada E7 dan E9. Definisi fungsi training pada kedua tahap tersebut belum tersimpan secara lengkap.

Oleh karena itu:

- Verifikasi hasil E9 dari prediksi tersimpan dapat dijalankan secara independen tanpa training.
- Perhitungan ulang metrik telah berhasil diverifikasi pada seluruh 20 hasil prediksi.
- Keseluruhan training end-to-end dari runtime kosong belum terverifikasi.
- Penggunaan fitur Run All masih memerlukan penyempurnaan dependensi, definisi fungsi, dan pengujian ulang pada runtime baru.
- Random seed membantu reproduksibilitas, tetapi tidak menjamin hasil numerik yang identik pada lingkungan komputasi berbeda.

---

## 13. Result Visualization

Grafik hasil akhir tersedia dalam direktori:

```text
E9_Final_Proposed_Method/Visualization/
```

| File | Description |
|---|---|
| E9_01_Final_Performance_Comparison.png | Comparison of MSE, RMSE, MAE, and MAPE |
| E9_02_Outer_MSE_Per_Fold.png | MSE across ten folds |
| E9_03_Improvement_Per_Fold.png | MSE improvement per fold |
| E9_04_Prediction_Horizon_Performance.png | Performance across prediction horizons |
| E9_05_Actual_vs_Predicted.png | Actual versus predicted values |
| E9_06_Prediction_Scatter.png | Prediction scatter plot |
| E9_07_Residual_Analysis.png | Residual error analysis |
| E9_08_Computational_Efficiency.png | Model computational efficiency |
| E9_09_Inner_Validation_Learning_Curves.png | Inner validation learning curves |

Keterangan label grafik:

- E5 Reference: E9.0 Systematically Tuned Reference.
- Proposed CNN-LSTM: E9.1 Final Proposed Model.
- Actual: nilai konsumsi listrik aktual.

---

## 14. Research Findings

Berdasarkan seluruh eksperimen yang dilakukan, diperoleh temuan berikut:

1. Replikasi arsitektur CNN-LSTM tidak secara langsung menghasilkan performa yang sama dengan paper original karena perbedaan kondisi dataset dan eksperimen.

2. Initial GA menghasilkan pengurangan rata-rata jumlah parameter sebesar 70.01%, tetapi hanya menurunkan MSE sebesar 1.86% terhadap replikasi yang digunakan dalam audit E0.

3. Pemilihan optimizer RMSprop memberikan penurunan outer test MSE sebesar 45.15% terhadap baseline Adam pada E3.

4. Penggunaan MAE sebagai loss function memberikan penurunan outer test MSE sebesar 6.49% terhadap baseline MSE loss pada E5.

5. Penambahan jumlah training windows melalui strategi sampling alternatif tidak menjamin peningkatan performa prediksi.

6. Early stopping mengurangi jumlah epoch dan waktu pelatihan, tetapi tidak selalu meningkatkan akurasi outer test.

7. Peningkatan kompleksitas arsitektur CNN-LSTM tidak menjamin peningkatan kemampuan generalisasi.

8. Tuning sistematis membantu mendefinisikan ulang ruang pencarian Genetic Algorithm dari 1,296 menjadi 72 kombinasi.

9. Final Proposed Model E9.1 menghasilkan penurunan MSE sebesar 44.37% dibandingkan hasil replikasi secara deskriptif.

10. E9.0 menghasilkan performa prediksi lebih baik dibandingkan E9.1 dengan jumlah parameter yang lebih sedikit.

11. Refined GA belum menunjukkan peningkatan akurasi tambahan terhadap konfigurasi hasil tuning sistematis.

12. Perbedaan performa E9.0 dan E9.1 tidak signifikan secara statistik berdasarkan pengujian yang dilakukan.

---

## 15. Research Limitations

Penelitian ini memiliki beberapa keterbatasan:

- Penggunaan subset sebesar 0.47485% dari dataset bersih.
- Keterbatasan sumber daya komputasi dan anggaran pencarian GA.
- Belum dilakukan evaluasi menggunakan beberapa random seed secara sistematis.
- Variasi hasil replikasi antar-eksekusi.
- Penggunaan kembali partisi cross-validation selama proses pengembangan.
- GroupKFold belum merepresentasikan evaluasi forecasting kronologis sepenuhnya.
- Sliding windows yang saling overlap menyebabkan dependensi antar-sampel.
- Waktu komputasi belum mencakup seluruh biaya pencarian hyperparameter.
- Terdapat perbedaan signature pada hasil E3 tersimpan yang membatasi klaim reproduksibilitas.
- Notebook training end-to-end dari runtime kosong masih memerlukan penyempurnaan.

Pengembangan selanjutnya dapat menggunakan dataset penuh, evaluasi kronologis, data pengujian independen, beberapa random seed, serta multi-objective optimization yang mempertimbangkan akurasi, kompleksitas model, dan waktu komputasi.

---

## 16. Conclusion

Penelitian berhasil mereplikasi arsitektur CNN-LSTM Kim dan Cho dengan jumlah parameter yang sama, yaitu 192,988 trainable parameters.

Modifikasi pertama menggunakan Genetic Algorithm memberikan penurunan rata-rata kesalahan prediksi yang terbatas, meskipun mampu mengurangi kompleksitas model secara substansial.

Investigasi lanjutan melalui rangkaian eksperimen E0–E9 menunjukkan bahwa tuning sistematis terhadap konfigurasi pelatihan, khususnya optimizer RMSprop dan loss function MAE, memberikan kontribusi penting terhadap peningkatan performa CNN-LSTM.

Final Proposed Model E9.1 menghasilkan MSE sebesar 0.481006, lebih rendah secara deskriptif dibandingkan hasil replikasi sebesar 0.864713 dan Initial GA sebesar 0.848619.

Namun, Systematically Tuned Reference E9.0 memperoleh MSE yang lebih rendah, yaitu 0.464047, dengan jumlah parameter yang lebih sedikit.

Dengan demikian, tuning sistematis terbukti bermanfaat secara empiris pada kondisi eksperimen ini, sedangkan manfaat tambahan Genetic Algorithm terhadap akurasi prediksi belum terbukti secara signifikan.

---

## 17. References

[1] T. Y. Kim and S. B. Cho, "Predicting residential energy consumption using CNN-LSTM neural networks," Energy, vol. 182, pp. 72–81, 2019.

https://doi.org/10.1016/j.energy.2019.05.230

[2] R. Gonçalves, V. M. Ribeiro, and F. L. Pereira, "Variable Split Convolutional Attention: A novel Deep Learning model applied to the household electric power consumption," Energy, vol. 274, 2023.

https://doi.org/10.1016/j.energy.2023.127321

[3] N. B. Badhe et al., "An optimized system for predicting energy usage in smart grids using temporal fusion transformer and Aquila optimizer," Frontiers in Artificial Intelligence, vol. 8, 2025.

https://doi.org/10.3389/frai.2025.1542320

[4] H. N. Patat, M. Y. Erten, and H. Aydilek, "Multi-step hourly electrical load forecasting for a single household: A hybrid deep learning approach based on CNN, BiGRU, and Attention Mechanism," International Journal of Energy Studies, vol. 11, no. 1, pp. 255–274, 2026.

https://doi.org/10.58559/ijes.1826202

[5] G. Hebrail and A. Berard, "Individual Household Electric Power Consumption," UCI Machine Learning Repository, 2006.

https://doi.org/10.24432/C58K54

---

## 18. Code Attribution and Third-Party Libraries

Implementasi penelitian menggunakan library open-source dan dokumentasi resmi berikut:

| Library / Source | Usage | Reference |
|---|---|---|
| TensorFlow | Deep learning model and training | https://www.tensorflow.org/ |
| Keras | CNN-LSTM architecture, optimizers and callbacks | https://keras.io/ |
| NumPy | Numerical computation | https://numpy.org/ |
| pandas | Dataset and result processing | https://pandas.pydata.org/ |
| scikit-learn | GroupKFold, GroupShuffleSplit, MinMaxScaler and evaluation | https://scikit-learn.org/ |
| SciPy | Statistical significance analysis | https://scipy.org/ |
| statsmodels | Time-series analysis utilities | https://www.statsmodels.org/ |
| Matplotlib | Result visualization | https://matplotlib.org/ |
| seaborn | Statistical visualization | https://seaborn.pydata.org/ |
| joblib | Checkpoint management | https://joblib.readthedocs.io/ |
| PyYAML | Environment dependency | https://pyyaml.org/ |
| Jedi | Notebook dependency | https://jedi.readthedocs.io/ |
| IPython | Interactive computation | https://ipython.org/ |
| Google Colab | Computational environment | https://colab.research.google.com/ |
| UCI Repository | Dataset source | https://archive.ics.uci.edu/ |

Arsitektur CNN-LSTM direimplementasikan berdasarkan metodologi yang dijelaskan dalam penelitian Kim dan Cho (2019).

Tidak terdapat klaim bahwa source code original Kim dan Cho disalin secara langsung.

Dalam audit notebook, belum ditemukan deklarasi sumber snippet eksternal yang spesifik. Apabila terdapat kode yang diadaptasi dari GitHub, Stack Overflow, tutorial, atau sumber pihak ketiga lainnya, sumber, penulis, bagian kode, dan lisensi terkait harus ditambahkan pada bagian atribusi ini sebelum publikasi repository.

---

## 19. Team Member Contributions

| Member | Contribution |
|---|---|
| Mirza Nuria Husna | CNN-LSTM replication, experimental design, systematic hyperparameter tuning, GA optimization, performance analysis, manuscript preparation, and presentation materials. |
| Ichlasul Amalia Firdaus | CNN-LSTM replication, experimental development, GA optimization, performance analysis, and presentation materials. |
| Taufiq Royani | Computational resource support through Google Colab Pro for model training and Genetic Algorithm experiments. |

---

## 20. Generative AI Usage Disclosure

Generative AI (ChatGPT) digunakan sebagai alat bantu dalam:

- Pengembangan dan pemeriksaan kode Python.
- Penyusunan dan evaluasi eksperimen CNN-LSTM.
- Pengembangan metode Genetic Algorithm.
- Interpretasi hasil simulasi dan analisis statistik.
- Penyusunan dokumentasi penelitian.
- Penyuntingan tata bahasa dan terjemahan laporan akademik.

Seluruh hasil numerik penelitian berasal dari eksperimen dan output notebook yang tersimpan. Anggota kelompok bertanggung jawab terhadap validitas eksperimen, akurasi analisis, atribusi kode, serta isi akhir laporan.

---

**School of Electrical Engineering**

**Telkom University — 2026**
