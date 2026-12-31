
# Replication and Systematic Hyperparameter Tuning of CNN-LSTM with Genetic Algorithm for Residential Electricity Consumption Forecasting

## Identitas Penelitian

**Tugas Besar Pembelajaran Mendalam**

**School of Electrical Engineering — Telkom University**

### Kelompok 2

| Nama | NIM |
|---|---|
| Mirza Nuria Husna | 201012610028 |
| Ichlasul Amalia Firdaus | 201012610035 |
| Taufiq Royani | 201012610046 |

**Notebook:** [HASIL AKHIR.ipynb](./HASIL%20AKHIR.ipynb)

---

## 1. Research Overview

Penelitian ini bertujuan untuk mereplikasi dan mengembangkan model Convolutional Neural Network–Long Short-Term Memory (CNN-LSTM) yang diusulkan oleh Kim dan Cho (2019) untuk prediksi konsumsi listrik rumah tangga.

Karena keterbatasan sumber daya komputasi, penelitian menggunakan subset dari dataset Individual Household Electric Power Consumption (IHEPC). Model menerima data historis selama 60 menit dengan 10 fitur masukan untuk memprediksi Global Active Power selama 60 menit berikutnya.

Modifikasi pertama dilakukan dengan mengintegrasikan Genetic Algorithm (GA) untuk menentukan konfigurasi hyperparameter CNN-LSTM secara otomatis. Namun, hasil optimasi awal menunjukkan peningkatan akurasi yang terbatas.

Oleh karena itu, dilakukan investigasi dan tuning sistematis terhadap strategi sampling, optimizer, learning rate, batch size, loss function, regularisasi, early stopping, serta arsitektur CNN-LSTM.

Hasil investigasi tersebut digunakan sebagai dasar untuk mendefinisikan ulang ruang pencarian Genetic Algorithm dan menentukan konfigurasi model yang dievaluasi pada tahap akhir penelitian.

### 1.1 Research Objectives

- Mereplikasi arsitektur CNN-LSTM dari penelitian Kim dan Cho (2019).
- Mengevaluasi performa CNN-LSTM pada kondisi keterbatasan data dan komputasi.
- Mengimplementasikan Genetic Algorithm untuk optimasi hyperparameter.
- Menginvestigasi pengaruh konfigurasi dataset, pelatihan, dan arsitektur terhadap performa prediksi.
- Menyempurnakan ruang pencarian GA berdasarkan hasil tuning sistematis.
- Mengevaluasi performa prediksi, kompleksitas model, dan efisiensi komputasi.

### 1.2 Research Workflow

1. Original Paper Review.
2. Dataset Preparation and Sampling.
3. CNN-LSTM Replication.
4. Initial Genetic Algorithm Optimization.
5. Experimental Audit and Problem Identification.
6. Systematic Hyperparameter Tuning.
7. Refined Genetic Algorithm Optimization.
8. Final Model Evaluation.
9. Performance and Statistical Analysis.
10. Research Findings and Conclusion.

---

## 2. Original Reference Paper

Penelitian ini mengacu pada jurnal:

**T. Y. Kim and S. B. Cho, "Predicting residential energy consumption using CNN-LSTM neural networks," Energy, vol. 182, pp. 72–81, 2019.**

DOI: https://doi.org/10.1016/j.energy.2019.05.230

### 2.1 Original Paper vs Replication

| Characteristic | Original Paper | Replication |
|---|---|---|
| Dataset | IHEPC | IHEPC |
| Raw observations | 2,075,259 | 2,075,259 |
| Missing observations | 25,979 | 25,979 |
| Cleaned observations | 2,049,280 | 2,049,280 |
| Dataset subset | Not reported | 9,731 observations |
| Sampling ratio | Not reported | 0.47485% |
| Temporal resolution | Minute, hour, day, week | Minute |
| Input sequence | 60 minutes | 60 minutes |
| Prediction horizon | 60 minutes | 60 minutes |
| Input features | 10 | 10 |
| CNN layers | 2 | 2 |
| LSTM layers | 1 | 1 |
| CNN filters | 64, 64 | 64, 64 |
| LSTM units | 64 | 64 |
| Dense units | 32 | 32 |
| Trainable parameters | 192,988 | 192,988 |
| Cross-validation | 10-fold | 10-fold GroupKFold |
| Genetic Algorithm | Future research suggestion | Implemented in modification |

Pemilihan Adam, learning rate 0.001, batch size 512, dan MSE sebagai loss function pada model replikasi merupakan konfigurasi implementasi lokal. Konfigurasi tersebut tidak diklaim sebagai hyperparameter CNN-LSTM yang secara eksplisit dilaporkan pada paper original.

### 2.2 Original Paper Performance

| Temporal Resolution | MSE | RMSE | MAE | MAPE (%) |
|---|---:|---:|---:|---:|
| Minute | 0.3738 | 0.6114 | 0.3493 | 34.84 |
| Hour | 0.3549 | 0.5957 | 0.3317 | 32.83 |
| Day | 0.1037 | 0.3221 | 0.2569 | 31.83 |
| Week | 0.0952 | 0.3085 | 0.2382 | 31.84 |

Penelitian ini difokuskan pada resolusi menit karena keterbatasan cakupan temporal subset.

Hasil paper original digunakan sebagai pembanding eksternal dengan mempertimbangkan perbedaan ukuran dataset dan protokol evaluasi.

---

## 3. Dataset and Preprocessing

### 3.1 Dataset Source

Dataset yang digunakan adalah **Individual Household Electric Power Consumption (IHEPC)** dari UCI Machine Learning Repository.

- Dataset: Individual Household Electric Power Consumption.
- Location: Sceaux, France.
- Period: December 2006 – November 2010.
- Temporal resolution: One minute.
- Forecasting target: Global Active Power (kW).
- Dataset file: household_power_consumption.txt.

**Dataset URL:**

https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

**Dataset DOI:**

https://doi.org/10.24432/C58K54

### 3.2 Dataset Characteristics

| Characteristic | Value |
|---|---:|
| Raw observations | 2,075,259 |
| Missing observations | 25,979 |
| Cleaned observations | 2,049,280 |
| Target sampling ratio | 0.48% |
| Target sampled observations | 9,837 |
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

Metode ini digunakan untuk mempertahankan sebagian cakupan temporal dataset dengan tetap mempertimbangkan keterbatasan sumber daya komputasi.

Setiap blok temporal memiliki panjang minimum 120 observasi kontinu untuk memenuhi kebutuhan 60 menit input dan 60 menit target prediksi.

Alokasi Desember 2006 hanya menghasilkan 106 observasi sehingga tidak memenuhi panjang minimum blok. Oleh karena itu, jumlah observasi aktual yang digunakan adalah 9,731 observasi, yang terbagi menjadi 47 blok temporal.

Proses sliding window menghasilkan 4,138 pasangan input-output yang valid.

Sliding window tidak diperbolehkan melintasi batas blok temporal atau diskontinuitas waktu.

### 3.4 Feature Engineering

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

Scaler di-fit hanya menggunakan data training pada setiap fold. Parameter normalisasi yang diperoleh kemudian digunakan pada data validation dan testing untuk menghindari data leakage.

Seluruh prediksi dikembalikan ke skala asli sebelum perhitungan metrik evaluasi.

### 3.6 Model Input and Output

| Component | Dimension |
|---|---|
| Input sequence | 60 × 10 |
| CNN input | 60 × 10 × 1 |
| Output sequence | 60 |
| Input duration | 60 minutes |
| Prediction duration | 60 minutes |

---

## 4. Training, Validation, and Testing

### 4.1 Cross-Validation Strategy

Penelitian menggunakan 10-fold GroupKFold Cross-Validation dengan blok temporal sebagai kelompok data.

Pada tahap pencarian hyperparameter, outer training set dibagi kembali menggunakan GroupShuffleSplit dengan target validation ratio sebesar 20% dari kelompok outer training.

Pembagian data nominal adalah:

- Outer training: 90%.
- Outer testing: 10%.
- Inner training: 80% dari outer training.
- Inner validation: 20% dari outer training.

Dengan demikian, rasio nominal terhadap keseluruhan dataset adalah 72% training, 18% validation, dan 10% testing.

### 4.2 Data Splitting Ratio

| Data Split | Nominal Ratio | Actual Ratio |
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

Persentase aktual tersebut merupakan rata-rata pembagian data pada sepuluh fold dalam eksperimen GA pertama menggunakan sampling S0.

Perbedaan antara rasio nominal dan aktual terjadi karena setiap blok temporal memiliki jumlah observasi yang berbeda.

### 4.4 Data Splitting Across Research Stages

| Research Stage | Training | Validation | Testing |
|---|---:|---:|---:|
| Original paper | Approximately 90% | Not reported | Approximately 10% |
| CNN-LSTM replication | 90% | — | 10% |
| Initial GA search | 72% | 18% | 10% reserved |
| Systematic tuning E2–E7 | 72% | 18% | 10% reserved |
| Refined GA search E8 | 72% | 18% | Not evaluated |
| E9.0 final training | 90% | — | 10% |
| E9.1 refit epoch selection | 72% | 18% | 10% reserved |
| E9.1 final training | 90% | — | 10% |

Setelah hyperparameter ditentukan, model dilatih ulang menggunakan seluruh outer training set sehingga pembagian final training kembali menjadi sekitar 90% training dan 10% testing.

Data outer test tidak digunakan untuk memperbarui bobot model atau memonitor early stopping.

Partisi cross-validation digunakan kembali sepanjang pengembangan penelitian sehingga evaluasi akhir bersifat eksploratif, bukan independent holdout evaluation.

---

## 5. CNN-LSTM Model Architecture

CNN-LSTM menggabungkan kemampuan CNN dalam mengekstraksi hubungan antarfitur dan kemampuan LSTM dalam mempelajari dependensi temporal.

### 5.1 Architecture Comparison

| Layer | Original | Replica | E9.0 Reference | E9.1 Proposed |
|---|---|---|---|---|
| Input | 60 × 10 | 60 × 10 | 60 × 10 | 60 × 10 |
| Conv2D 1 filters | 64 | 64 | 64 | 96 |
| Kernel size | 2 × 1 | 2 × 1 | 2 × 1 | 2 × 1 |
| Activation | ReLU | ReLU | ReLU | ReLU |
| MaxPooling 1 | 2 × 1 | 2 × 1 | 2 × 1 | 2 × 1 |
| Conv2D 2 filters | 64 | 64 | 64 | 96 |
| Kernel size | 2 × 1 | 2 × 1 | 2 × 1 | 2 × 1 |
| Activation | ReLU | ReLU | ReLU | ReLU |
| MaxPooling 2 | 2 × 1 | 2 × 1 | 2 × 1 | 2 × 1 |
| TimeDistributed Flatten | Yes | Yes | Yes | Yes |
| LSTM units | 64 | 64 | 64 | 64 |
| LSTM activation | tanh | tanh | tanh | tanh |
| Dense units | 32 | 32 | 32 | 32 |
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

E9.0 merupakan CNN-LSTM hasil tuning sistematis yang mengacu pada konfigurasi E5.

E9.1 merupakan model usulan akhir yang dipertahankan melalui seleksi Genetic Algorithm lanjutan pada E8.

---

## 6. Genetic Algorithm Optimization

### 6.1 Initial Genetic Algorithm

Pada modifikasi pertama, Genetic Algorithm digunakan untuk mengoptimalkan enam hyperparameter.

**Chromosome:**

[F1, F2, LSTM Units, Dense Units, Learning Rate, Batch Size]

| Hyperparameter | Search Space |
|---|---|
| CNN filters 1 | 16, 32, 64 |
| CNN filters 2 | 16, 32, 64 |
| LSTM units | 16, 32, 64 |
| Dense units | 16, 32, 64 |
| Learning rate | 0.0001, 0.0005, 0.001, 0.005 |
| Batch size | 64, 128, 256, 512 |

Total search space: **1,296 combinations.**

Rata-rata kandidat unik yang dievaluasi adalah 22.6 kandidat per fold, atau sekitar 1.74% dari keseluruhan ruang pencarian.

GA pertama mempertahankan Adam sebagai optimizer dan MSE sebagai loss function.

### 6.2 Refined Genetic Algorithm (E8)

Setelah dilakukan tuning sistematis, ruang pencarian GA didefinisikan ulang menjadi lima hyperparameter.

**Chromosome:**

[CNN Filters, LSTM Units, Learning Rate, Loss Function, Early Stopping]

| Hyperparameter | Search Space |
|---|---|
| CNN filters (shared) | 32, 64, 96 |
| LSTM units | 32, 64, 96 |
| Learning rate | 0.0005, 0.001 |
| Loss function | MSE, MAE |
| Early stopping | True, False |

Total search space: **72 combinations.**

Jumlah kombinasi potensial berkurang sebesar **94.44%** dibandingkan ruang pencarian GA pertama.

Optimizer RMSprop, batch size 512, dan dense units 32 dipertahankan berdasarkan konfigurasi pengembangan sebelumnya.

### 6.3 GA Configuration Comparison

| Configuration | Initial GA | Refined GA |
|---|---|---|
| Number of genes | 6 | 5 |
| Search space | 1,296 | 72 |
| Population size | 6 | 6 |
| Search budget | 5 generations/fold | 12 evaluations/configuration |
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

Refined GA melakukan screening pada fold 1, 4, 7, dan 10, kemudian mengonfirmasi kandidat terpilih menggunakan sepuluh fold validasi.

Pengurangan ruang pencarian tidak secara langsung membuktikan pengurangan total biaya komputasi karena prosedur evaluasi kandidat juga berubah.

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
| E8 | Refined Genetic Algorithm | Search space and mutation rate |
| E9 | Final evaluation | E9.0 Reference vs E9.1 Proposed |

Penamaan eksperimen mengikuti notebook penelitian. Tidak terdapat eksperimen tersendiri dengan label E1.

### 7.2 Temporal Sampling Strategy (E2)

| Scenario | Target Temporal Blocks | Validation MSE |
|---|---:|---:|
| S0 | 47 | **0.955603** |
| S1 | 30 | 1.265429 |
| S2 | 20 | 1.047849 |
| S3 | 15 | 1.240661 |

Selected sampling: **S0.**

Penambahan jumlah sliding windows melalui pengurangan jumlah blok dan perpanjangan blok temporal tidak menjamin peningkatan akurasi prediksi.

### 7.3 Optimizer Comparison (E3)

| Optimizer | Validation MSE |
|---|---:|
| Adam | 0.968277 |
| AdamW | 0.960300 |
| RMSprop | **0.553429** |
| Nadam | 0.933487 |

Selected optimizer: **RMSprop.**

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

- Learning rate: **0.0005**.
- Batch size: **512**.

### 7.5 Loss Function Comparison (E5)

| Loss Function | Validation MSE |
|---|---:|
| MSE | 0.532868 |
| MAE | **0.507071** |
| Huber | 0.521162 |
| Scaled LogCosh | 0.521693 |

Selected loss function: **MAE.**

### 7.6 Regularization and Early Stopping (E6)

| Scenario | Method | Validation MSE |
|---|---|---:|
| E6.0 | Baseline | 0.508774 |
| E6.1 | L2 | 0.516411 |
| E6.2 | Early Stopping | **0.508717** |
| E6.3 | L2 + Early Stopping | 0.510437 |

Early stopping mengurangi jumlah epoch dan durasi pelatihan, tetapi tidak meningkatkan MSE pada outer test.

### 7.7 Architecture Tuning (E7)

Tujuh konfigurasi arsitektur CNN-LSTM diuji dengan memvariasikan jumlah CNN filters dan LSTM units.

| Parameter | E7.0 Baseline | E7.4 Selected |
|---|---:|---:|
| CNN filters 1 | 64 | 96 |
| CNN filters 2 | 64 | 96 |
| LSTM units | 64 | 64 |
| Dense units | 32 | 32 |
| Trainable parameters | 192,988 | 285,276 |
| Validation MSE | 0.509868 | **0.492558** |
| Outer test MSE | **0.471743** | 0.477065 |

Selected architecture based on validation: **E7.4.**

Peningkatan kapasitas arsitektur memberikan MSE validasi yang lebih rendah, tetapi tidak memberikan peningkatan MSE pada outer test.

### 7.8 Refined Genetic Algorithm Results (E8)

| GA Configuration | Mutation Rate | Screening MSE | Full Validation MSE |
|---|---:|---:|---:|
| GA-1 | 0.15 | 0.428052 | 0.505130 |
| GA-2 | 0.45 | 0.429192 | 0.509052 |

Hasil full validation terhadap kandidat terpilih:

| Candidate | Full Validation MSE |
|---|---:|
| F96_U64_LR0.0005_MAE_ES1 | **0.501892** |
| F64_U64_LR0.0010_MAE_ES0 | 0.505130 |
| F64_U64_LR0.0005_MAE_ES0 | 0.509052 |
| F64_U64_LR0.0005_MAE_ES1 | 0.512158 |

Final retained chromosome:

| Hyperparameter | Selected Value |
|---|---|
| CNN filters | 96 |
| LSTM units | 64 |
| Learning rate | 0.0005 |
| Loss function | MAE |
| Early stopping | True |

Kandidat terbaik merupakan konfigurasi referensi E7 yang telah dimasukkan dalam populasi awal GA.

Refined GA tidak menemukan kandidat baru yang mampu mengungguli konfigurasi tersebut berdasarkan full validation MSE.

---

## 8. Research Results

### 8.1 Overall Inner Validation Performance

| Experiment | Baseline MSE | Selected MSE | Selected Configuration |
|---|---:|---:|---|
| E2 | 0.955603 | 0.955603 | S0 |
| E3 | 0.968277 | 0.553429 | RMSprop |
| E4 | 0.551702 | 0.532733 | LR 0.0005, Batch 512 |
| E5 | 0.532868 | 0.507071 | MAE |
| E6 | 0.508774 | 0.508717 | Early Stopping |
| E7 | 0.509868 | 0.492558 | E7.4 |
| E8 | 0.501892 | 0.501892 | E7 Reference |

### 8.2 Overall Outer Test Performance

| Experiment | Baseline MSE | Selected MSE | Improvement (%) |
|---|---:|---:|---:|
| E2 | 0.868923 | 1.378895 | -58.69 |
| E3 | 0.893803 | 0.490232 | +45.15 |
| E4 | 0.494187 | 0.557311 | -12.77 |
| E5 | 0.496296 | 0.464069 | +6.49 |
| E6 | 0.464397 | 0.470156 | -1.24 |
| E7 | 0.471743 | 0.477065 | -1.13 |
| E9 | 0.464047 | 0.481006 | -3.65 |

Nilai improvement positif menunjukkan penurunan error, sedangkan nilai negatif menunjukkan peningkatan error.

E2 dan E4 menggunakan strategi pemilihan konfigurasi secara adaptif pada setiap fold. E8 tidak dimasukkan dalam tabel outer test karena hanya melakukan seleksi berdasarkan inner validation.

Setiap eksperimen memiliki baseline masing-masing sehingga persentase peningkatan tidak dapat dijumlahkan secara langsung.

### 8.3 Overall Predictive Performance and Model Complexity

| Model | MSE (kW²) | RMSE (kW) | MAE (kW) | MAPE (%) | Trainable Parameters |
|---|---:|---:|---:|---:|---:|
| Original Paper | 0.373800 | 0.611400 | 0.349300 | 34.84 | 192,988 |
| Persistence Baseline (E0) | 0.599954 | 0.750283 | 0.425368 | 58.14 | — |
| CNN-LSTM Replica | 0.864713 | 0.910204 | 0.649699 | 111.19 | 192,988 |
| Initial GA-CNN-LSTM | 0.848619 | 0.874430 | 0.616281 | 97.62 | 57,871.2 |
| E9.0 Systematically Tuned Reference | **0.464047** | **0.663629** | **0.407633** | **59.94** | 192,988 |
| E9.1 Final Proposed CNN-LSTM | 0.481006 | 0.677096 | 0.415934 | 62.21 | 285,276 |

**Model descriptions:**

- Original Paper: hasil penelitian Kim dan Cho (2019).
- Persistence Baseline: metode prediksi sederhana menggunakan nilai observasi terakhir sebagai prediksi seluruh horizon.
- CNN-LSTM Replica: hasil replikasi arsitektur original menggunakan subset dataset yang digunakan dalam audit E0.
- Initial GA-CNN-LSTM: model hasil modifikasi pertama menggunakan Genetic Algorithm.
- E9.0 Reference: CNN-LSTM hasil tuning sistematis berdasarkan konfigurasi E5.
- E9.1 Final Proposed: model usulan akhir yang dipertahankan melalui refined Genetic Algorithm.

Nilai bold menunjukkan error terendah di antara model CNN-LSTM lokal dalam tabel.

Jumlah parameter Initial GA merupakan rata-rata sepuluh model yang berbeda antar-fold.

Persistence memiliki nilai MAPE lokal lebih rendah dibandingkan kedua model E9.

Hasil paper original merupakan pembanding eksternal karena menggunakan kondisi dataset dan evaluasi yang berbeda.

### 8.4 Final Proposed Model Improvement

Perbandingan model usulan akhir E9.1 terhadap CNN-LSTM Replica:

| Metric | CNN-LSTM Replica | Final Proposed E9.1 | Error Reduction |
|---|---:|---:|---:|
| MSE | 0.864713 | 0.481006 | 44.37% |
| RMSE | 0.910204 | 0.677096 | 25.61% |
| MAE | 0.649699 | 0.415934 | 35.98% |
| MAPE | 111.19% | 62.21% | 44.05% |

Peningkatan tersebut merupakan hasil keseluruhan proses pengembangan secara deskriptif dan tidak dapat diatribusikan kepada Genetic Algorithm saja.

### 8.5 Model Complexity and Computational Efficiency

| Indicator | E9.0 Reference | E9.1 Final Proposed |
|---|---:|---:|
| Trainable parameters | 192,988 | 285,276 |
| Mean final training epochs | 100 | 61.1 |
| Mean training time (seconds/fold) | 26.305003 | 23.549036 |
| Mean inference time (seconds/fold) | 0.317777 | 0.338619 |
| MSE standard deviation | 0.218879 | 0.217983 |

Dibandingkan E9.0, model E9.1 menghasilkan:

- Peningkatan trainable parameters sebesar 47.82%.
- Pengurangan rata-rata epoch sebesar 38.90%.
- Pengurangan waktu final training sebesar 10.48%.

Waktu pelatihan tersebut tidak mencakup seluruh biaya pencarian Genetic Algorithm dan preprocessing.

### 8.6 Statistical Significance Analysis

Significance level: **0.05.**

| Metric | Paired t-test p-value | Wilcoxon p-value | Significant |
|---|---:|---:|---|
| MSE | 0.143607 | 0.160156 | No |
| RMSE | 0.143938 | 0.193359 | No |
| MAE | 0.307341 | 0.492188 | No |
| MAPE | 0.443367 | 0.431641 | No |

### 8.7 Paired MSE Analysis

| Indicator | Result |
|---|---:|
| Mean paired difference (reference - proposed) | -0.016958 |
| MSE improvement | -3.65% |
| Improved folds | 3/10 |
| Worsened folds | 7/10 |
| Cohen's dz | -0.506615 |
| 95% Confidence Interval | [-0.040904, 0.006987] |

Seluruh p-value lebih besar dari 0.05. Dengan demikian, tidak terdapat bukti statistik yang cukup untuk menyatakan perbedaan performa yang signifikan antara E9.0 dan E9.1.

Hasil ini tidak membuktikan bahwa kedua model ekuivalen. Interpretasi statistik juga perlu mempertimbangkan dependensi antar-fold.

### 8.8 Final Evaluation Integrity

Verifikasi hasil evaluasi dilakukan terhadap seluruh model E9.0 dan E9.1 menggunakan hasil prediksi yang tersimpan.

| Verification | Result |
|---|---|
| E9.0 trained models | 10/10 Completed |
| E9.1 trained models | 10/10 Completed |
| Total trained models | 20/20 Completed |
| MSE verification | 20/20 Passed |
| RMSE verification | 20/20 Passed |
| MAE verification | 20/20 Passed |
| MAPE verification | 20/20 Passed |
| Actual target consistency | 10/10 Passed |
| Prediction window consistency | 10/10 Passed |
| Statistical analysis | Completed |
| Final performance evaluation | Completed |

Seluruh metrik evaluasi yang dihitung ulang menunjukkan kesesuaian dengan hasil eksperimen yang tersimpan dalam batas toleransi numerik.

Tidak dilakukan training tambahan pada tahap verifikasi hasil evaluasi.

---

## 9. Software and Library Requirements

### 9.1 Computational Environment

| Component | Specification |
|---|---|
| Programming language | Python |
| Development environment | Google Colaboratory |
| Operating environment | Linux x86_64 |
| Hardware accelerator | GPU |
| GPU type | T4 (notebook metadata) |
| Deep learning framework | TensorFlow and Keras |
| Notebook format | Jupyter Notebook (.ipynb) |

### 9.2 Library Versions

Versi library berikut berasal dari output pemeriksaan lingkungan pada notebook HASIL AKHIR.ipynb.

| Library | Recorded Version | Function |
|---|---|---|
| Python | 3.13.18 | Programming language |
| TensorFlow | 2.22.0 | Deep learning framework |
| Keras | 3.15.1 | Model development and training |
| NumPy | 2.4.6 | Numerical computation |
| pandas | 2.2.3 | Data processing |
| scikit-learn | 1.6.1 | Preprocessing and cross-validation |
| SciPy | 1.16.3 | Statistical analysis |
| statsmodels | 0.15.0 | Time-series analysis |
| Matplotlib | 3.10.0 | Visualization |
| joblib | 1.6.0 | Checkpoint management |
| PyYAML | 6.0.5 | Environment dependency |
| Jedi | 0.20.2 | Notebook dependency |
| seaborn | Not recorded | Statistical visualization |
| IPython | Not recorded | Interactive computation |

Versi tersebut merupakan versi lingkungan yang tercatat pada notebook penelitian. Perbedaan versi library dan hardware dapat menyebabkan variasi hasil numerik.

---

## 10. Repository Structure

Struktur penyimpanan penelitian yang disarankan:

| File / Directory | Description |
|---|---|
| README.md | Research documentation |
| HASIL AKHIR.ipynb | Main research notebook |
| E0_Experimental_Audit | Experimental audit results |
| E2_Sampling_Validation_v1 | Sampling strategy results |
| E3_Optimizer_Comparison | Optimizer comparison results |
| E4_LR_Batch_Comparison | Learning rate and batch size results |
| E5_Loss_Function_Comparison | Loss function comparison results |
| E6_Regularization_EarlyStopping | Regularization results |
| E7_Architecture_Tuning | Architecture tuning results |
| E8_GA_Optimization | Genetic Algorithm optimization results |
| E9_Final_Proposed_Method | Final evaluation results |
| Research Report | Research manuscript in IEEE format |
| Validation Documents | Experimental evidence and verification |

### Main Final Evaluation Files

| File | Description |
|---|---|
| E9_All_Results.csv | Complete evaluation results of 20 models |
| E9_Final_Performance_Summary.csv | Final performance summary |
| E9_Paired_Fold_Comparison.csv | Paired comparison across folds |
| E9_Horizon_Performance.csv | Forecast horizon evaluation |
| E9_Pooled_Performance.csv | Pooled prediction performance |
| E9_Final_Report.json | Final experimental report |
| Models | Trained CNN-LSTM models |
| Predictions | Actual and predicted values |
| Checkpoints | Experimental checkpoints |
| Visualization | Final result graphs |

---

## 11. How to Run

### Step 1 — Open Google Colab

Access Google Colab:

https://colab.research.google.com/

Download and open the notebook:

[HASIL AKHIR.ipynb](./HASIL%20AKHIR.ipynb)

### Step 2 — Configure Runtime

Select:

**Runtime > Change runtime type > GPU**

GPU acceleration is recommended for CNN-LSTM training and Genetic Algorithm experiments.

### Step 3 — Download Dataset

Download the Individual Household Electric Power Consumption dataset from UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

Extract the dataset and prepare the file:

`household_power_consumption.txt`

Place the dataset in the location specified in the dataset-loading section of the notebook.

### Step 4 — Prepare Google Drive

Mount Google Drive through the notebook's initialization cell.

The research uses the following main directory:

`/content/drive/MyDrive/CNN_LSTM_Replication/`

Experimental results are stored in:

`/content/drive/MyDrive/CNN_LSTM_Replication/GA_CNN_LSTM/Final_Training/`

Extract the experimental result archives into their corresponding directories when reproducing the saved results.

### Step 5 — Configure Libraries

Ensure that the required Python libraries are installed and available in the Google Colab runtime.

Refer to Section 9 for the recorded software and library versions.

Run the environment initialization and library import cells before executing subsequent stages.

### Step 6 — Execute Research Stages

| Stage | Execution Order |
|---|---:|
| Environment configuration | 1 |
| Dataset loading and preprocessing | 2 |
| Sampling and feature engineering | 3 |
| Cross-validation and sliding windows | 4 |
| CNN-LSTM replication | 5 |
| Initial Genetic Algorithm | 6 |
| Experimental audit E0–E0.1 | 7 |
| Systematic tuning E2–E7 | 8 |
| Refined Genetic Algorithm E8 | 9 |
| Final model evaluation E9 | 10 |
| Overall experimental analysis | 11 |

Execute the notebook cells according to their dependencies and research stages.

### Step 7 — Review Results

The final results can be reviewed through the saved CSV files, trained models, prediction files, statistical summaries, and visualization files.

The final evaluation consists of:

| Model | Number of Folds | Trained Models |
|---|---:|---:|
| E9.0 Reference | 10 | 10 |
| E9.1 Final Proposed | 10 | 10 |
| Total | — | 20 |

### Reproducibility Status

Seluruh hasil akhir E9 telah diverifikasi melalui perhitungan ulang metrik dari prediksi tersimpan.

Notebook mendokumentasikan tahapan eksperimen, training, evaluasi, dan pemulihan hasil penelitian. Beberapa tahap, khususnya E7 dan E9, masih bergantung pada checkpoint serta definisi fungsi dari runtime sebelumnya.

Pelaksanaan ulang seluruh training secara end-to-end dari runtime kosong masih memerlukan penyempurnaan dependensi dan pengujian tambahan.

---

## 12. Result Visualization

Grafik hasil akhir penelitian tersedia dalam direktori E9_Final_Proposed_Method.

| Visualization | Description |
|---|---|
| Final Predictive Performance Comparison | Comparison of MSE, RMSE, MAE, and MAPE |
| Outer MSE per Fold | MSE comparison across ten folds |
| Improvement per Fold | Prediction error improvement |
| Prediction Horizon Performance | Performance across 60 prediction horizons |
| Actual vs Predicted | Comparison of actual and predicted electricity consumption |
| Prediction Scatter | Distribution of actual and predicted values |
| Residual Analysis | Prediction residual distribution |
| Computational Efficiency | Comparison of model complexity and training efficiency |
| Inner Validation Learning Curves | Training and validation performance |

### Model Labels

- E5 Reference: E9.0 Systematically Tuned Reference.
- Proposed CNN-LSTM: E9.1 Final Proposed Model.
- Actual: nilai konsumsi listrik aktual.

Seluruh grafik berasal dari hasil eksperimen penelitian yang tersimpan.

---

## 13. Research Findings

Berdasarkan seluruh eksperimen, diperoleh temuan sebagai berikut:

1. Replikasi arsitektur CNN-LSTM tidak secara langsung menghasilkan performa yang sama dengan paper original karena perbedaan kondisi dataset dan eksperimen.

2. Initial Genetic Algorithm mengurangi rata-rata trainable parameters sebesar 70.01%, tetapi hanya menurunkan MSE sebesar 1.86% terhadap replikasi yang digunakan dalam audit E0.

3. Pemilihan optimizer RMSprop menurunkan outer test MSE sebesar 45.15% dibandingkan Adam pada eksperimen E3.

4. Penggunaan MAE sebagai loss function menurunkan outer test MSE sebesar 6.49% dibandingkan MSE loss pada eksperimen E5.

5. Penambahan jumlah training windows tidak menjamin peningkatan akurasi prediksi.

6. Early stopping mengurangi jumlah epoch dan waktu pelatihan, tetapi tidak selalu meningkatkan kemampuan generalisasi.

7. Peningkatan kapasitas arsitektur CNN-LSTM tidak menjamin penurunan prediction error.

8. Tuning sistematis membantu mendefinisikan ulang ruang pencarian Genetic Algorithm dari 1,296 menjadi 72 kombinasi potensial.

9. Final Proposed Model E9.1 menghasilkan penurunan MSE sebesar 44.37% terhadap CNN-LSTM Replica secara deskriptif.

10. E9.0 Reference memberikan performa prediksi lebih baik dibandingkan E9.1 dengan jumlah parameter yang lebih sedikit.

11. Refined Genetic Algorithm belum menunjukkan peningkatan akurasi tambahan terhadap konfigurasi hasil tuning sistematis.

12. Perbedaan performa E9.0 dan E9.1 tidak signifikan secara statistik berdasarkan pengujian yang dilakukan.

---

## 14. Research Limitations

Penelitian ini memiliki beberapa keterbatasan:

- Penggunaan subset sebesar 0.47485% dari dataset bersih.
- Keterbatasan sumber daya komputasi dan anggaran pencarian Genetic Algorithm.
- Belum dilakukan pengujian beberapa random seed secara sistematis.
- Variasi hasil replikasi antar-eksekusi.
- Penggunaan kembali partisi cross-validation sepanjang pengembangan.
- GroupKFold belum sepenuhnya merepresentasikan skenario forecasting kronologis.
- Sliding windows yang saling overlap menyebabkan dependensi antar-sampel.
- Pengukuran waktu komputasi belum mencakup keseluruhan proses pencarian hyperparameter.
- Perbedaan signature pada hasil E3 tersimpan membatasi klaim reproduksibilitas.
- Reproduksi seluruh training dari runtime kosong masih memerlukan penyempurnaan dan pengujian.

Future research dapat menggunakan dataset penuh, evaluasi kronologis, independent holdout testing, beberapa random seed, serta multi-objective optimization yang mempertimbangkan akurasi, kompleksitas model, dan biaya komputasi.

---

## 15. Conclusion

Penelitian berhasil mereplikasi arsitektur CNN-LSTM yang dikembangkan oleh Kim dan Cho dengan jumlah trainable parameters yang sama, yaitu 192,988.

Modifikasi pertama menggunakan Genetic Algorithm memberikan peningkatan performa prediksi yang terbatas, meskipun berhasil mengurangi kompleksitas arsitektur model secara substansial.

Investigasi lanjutan melalui eksperimen E0–E9 menunjukkan bahwa tuning sistematis terhadap konfigurasi pelatihan, khususnya pemilihan optimizer RMSprop dan loss function MAE, memberikan kontribusi penting terhadap peningkatan performa CNN-LSTM.

Final Proposed Model E9.1 menghasilkan:

- MSE: 0.481006.
- RMSE: 0.677096.
- MAE: 0.415934.
- MAPE: 62.21%.
- Trainable parameters: 285,276.

Dibandingkan dengan CNN-LSTM Replica, model usulan akhir menghasilkan penurunan MSE sebesar 44.37% secara deskriptif.

Namun, Systematically Tuned Reference E9.0 memberikan performa prediksi yang lebih baik dengan MSE sebesar 0.464047 dan jumlah parameter yang lebih sedikit.

Dengan demikian, tuning sistematis memberikan manfaat empiris dalam meningkatkan performa CNN-LSTM pada kondisi eksperimen yang digunakan, sedangkan manfaat tambahan Genetic Algorithm terhadap akurasi prediksi belum terbukti secara signifikan.

---

## 16. References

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

## 17. Code Attribution and Third-Party Libraries

Implementasi penelitian menggunakan library dan sumber berikut:

| Library / Source | Usage | Official Reference |
|---|---|---|
| TensorFlow | Deep learning training | https://www.tensorflow.org/ |
| Keras | CNN-LSTM architecture | https://keras.io/ |
| NumPy | Numerical computation | https://numpy.org/ |
| pandas | Data processing | https://pandas.pydata.org/ |
| scikit-learn | Preprocessing and cross-validation | https://scikit-learn.org/ |
| SciPy | Statistical analysis | https://scipy.org/ |
| statsmodels | Time-series analysis | https://www.statsmodels.org/ |
| Matplotlib | Visualization | https://matplotlib.org/ |
| seaborn | Statistical visualization | https://seaborn.pydata.org/ |
| joblib | Checkpoint management | https://joblib.readthedocs.io/ |
| PyYAML | Environment dependency | https://pyyaml.org/ |
| Jedi | Notebook dependency | https://jedi.readthedocs.io/ |
| IPython | Interactive computation | https://ipython.org/ |
| Google Colab | Computational environment | https://colab.research.google.com/ |
| UCI Repository | Dataset source | https://archive.ics.uci.edu/ |

Arsitektur CNN-LSTM direimplementasikan berdasarkan metodologi yang dijelaskan dalam penelitian Kim dan Cho (2019).

Implementasi tidak diklaim sebagai source code original milik Kim dan Cho.

Atribusi library dan dataset diberikan kepada pengembang dan pemilik sumber masing-masing.

Sumber snippet kode pihak ketiga yang spesifik belum teridentifikasi dalam dokumentasi notebook. Jika terdapat kode yang diadaptasi dari sumber eksternal, atribusi penulis, sumber, bagian kode, dan lisensinya perlu dicantumkan sesuai ketentuan sumber tersebut.

---

## 18. Team Member Contributions

| Member | Contribution |
|---|---|
| Mirza Nuria Husna | CNN-LSTM replication, experimental design, systematic hyperparameter tuning, GA optimization, performance analysis, manuscript preparation, and presentation materials. |
| Ichlasul Amalia Firdaus | CNN-LSTM replication, experimental development, GA optimization, performance analysis, and presentation materials. |
| Taufiq Royani | Computational resource support through Google Colab Pro for model training and Genetic Algorithm experiments. |

---

## 19. Generative AI Usage Disclosure

Generative AI (ChatGPT) digunakan sebagai alat bantu dalam:

- Pengembangan dan pemeriksaan kode Python.
- Penyusunan eksperimen CNN-LSTM.
- Pengembangan Genetic Algorithm.
- Interpretasi hasil eksperimen.
- Analisis statistik.
- Penyusunan dokumentasi penelitian.
- Penyuntingan tata bahasa dan terjemahan laporan akademik.

Seluruh hasil numerik penelitian berasal dari eksperimen dan output notebook yang tersimpan.

Anggota kelompok bertanggung jawab terhadap validitas eksperimen, akurasi analisis, atribusi kode, dan isi akhir laporan.

---

**School of Electrical Engineering**

**Telkom University — 2026**
