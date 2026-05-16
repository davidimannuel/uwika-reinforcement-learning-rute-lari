# 📘 Rangkuman Lengkap: Belajar Q-Learning dari Nol

---

## 1. Apa itu Reinforcement Learning (RL)?

Reinforcement Learning adalah metode machine learning di mana **agent** belajar mengambil keputusan melalui **trial and error** — mencoba berbagai aksi, mendapat feedback (reward/punishment), dan lama-kelamaan belajar strategi terbaik.

### Analogi
Seperti melatih anjing: beri hadiah saat melakukan hal benar, beri hukuman saat salah. Lama-kelamaan anjing belajar perilaku yang menghasilkan hadiah.

### Komponen Utama RL

| Komponen | Penjelasan | Contoh (Kasus Rute) |
|----------|-----------|---------------------|
| **Agent** | Si pembuat keputusan | Pencari jalan / navigator |
| **Environment** | Dunia tempat agent berinteraksi | Peta grid 5×5 |
| **State (S)** | Kondisi/posisi agent saat ini | Posisi (baris, kolom) di grid |
| **Action (A)** | Pilihan yang bisa diambil | Atas, Bawah, Kiri, Kanan |
| **Reward (R)** | Feedback dari environment | +100 (goal), -1 (langkah), -10 (tembok) |

### Siklus RL

```
Agent melihat State → Pilih Action → Dapat Reward → Pindah ke State baru → Ulangi
```

---

## 2. Desain Reward (Reward Shaping)

### Prinsip Utama
Reward harus mencerminkan **tujuan** yang ingin dicapai agent.

### Desain Reward untuk Kasus Rute Tercepat

| Event | Reward | Alasan |
|-------|--------|--------|
| Sampai tujuan (Goal) | **+100** | Hadiah besar, ini tujuan utama |
| Setiap langkah biasa | **-1** | Supaya agent cari jalan tercepat (ada "biaya" per langkah) |
| Nabrak tembok / keluar peta | **-10** | Hukuman supaya menghindari tempat yang tidak bisa dilewati |

### Kenapa Reward Per Langkah = -1 (Bukan 0)?

**Contoh Perhitungan:**

Rute A (5 langkah):
```
(-1) + (-1) + (-1) + (-1) + (-1) + 100 = 95
```

Rute B (20 langkah):
```
(-1 × 20) + 100 = 80
```

Agent belajar bahwa **Rute A (95) lebih baik dari Rute B (80)** → termotivasi cari rute terpendek.

Kalau reward per langkah = 0:
```
Rute A: 0 + 0 + 0 + 0 + 0 + 100 = 100
Rute B: (0 × 20) + 100 = 100
```

Sama saja! Agent tidak punya motivasi cari jalan tercepat.

**Bonus penting**: Reward = -1 juga membuat Q-Table lebih cepat terisi karena setiap langkah ada update, tidak harus menunggu sampai kebetulan menemukan Goal.

### Panduan Umum Desain Reward

1. **Goal reward >> step penalty** — Pastikan hadiah tujuan jauh lebih besar dari biaya langkah, supaya agent termotivasi sampai tujuan (bukan malah diam di tempat).
2. **Hindari reward terlalu sparse** — Kalau reward hanya ada di goal, agent kesulitan belajar di peta besar.
3. **Hindari reward terlalu dense** — Terlalu banyak jenis reward bikin agent bingung.
4. **Hati-hati reward hacking** — Agent bisa menemukan "jalan pintas" yang tidak kita inginkan.

### Masalah Reward Hacking (Farming Reward)

**Masalah**: Kalau kasih reward +1 setiap mendekati tujuan, agent bisa belajar bolak-balik maju-mundur untuk "farming" reward.

**Solusi-solusi**:
- **Jangan pakai reward mendekati tujuan** — cukup reward goal dan step penalty
- **Gunakan selisih jarak (Potential-Based)** — reward = jarak_sebelumnya - jarak_sekarang (bolak-balik menghasilkan 0)
- **Batasi jumlah langkah (Max Steps)** — kalau terlalu lama, episode gagal
- **Jangan reward state yang sudah dikunjungi** — mencegah loop

---

## 3. Apa itu Q-Learning?

Q-Learning adalah algoritma RL yang menyimpan "catatan pengalaman" dalam bentuk **Q-Table** dan mengupdate-nya berdasarkan pengalaman baru.

### Q-Table

Tabel yang menyimpan **Q-value** untuk setiap kombinasi **State × Action**.

**Contoh Q-Table (sebelum training — semua 0):**

| State | Atas | Bawah | Kiri | Kanan |
|-------|------|-------|------|-------|
| (0,0) | 0 | 0 | 0 | 0 |
| (0,1) | 0 | 0 | 0 | 0 |
| ... | ... | ... | ... | ... |

**Contoh Q-Table (setelah training):**

| State | Atas | Bawah | Kiri | Kanan |
|-------|------|-------|------|-------|
| (0,0) | -8.5 | **62.3** | -7.2 | 55.1 |
| (0,1) | 20.0 | 15.3 | 30.5 | **45.8** |
| ... | ... | ... | ... | ... |

Cara pakai: di setiap state, **pilih action dengan Q-value tertinggi**.

### Rumus Q-Learning

```
Q(s, a) = Q(s, a) + α × [R + γ × max Q(s', a') - Q(s, a)]
```

| Simbol | Nama | Penjelasan |
|--------|------|-----------|
| **Q(s, a)** | Q-value lama | Nilai saat ini di tabel untuk state s, action a |
| **α (alpha)** | Learning Rate | Seberapa cepat agent belajar (0 - 1) |
| **R** | Reward | Hadiah/hukuman yang didapat |
| **γ (gamma)** | Discount Factor | Seberapa penting reward masa depan (0 - 1) |
| **max Q(s', a')** | Max future Q | Nilai Q terbaik di state berikutnya |

### 📝 Contoh Perhitungan Rumus Q-Learning (Step by Step)

Kita gunakan peta kita. Hyperparameter: **α = 0.1, γ = 0.9**

#### Skenario 1: Langkah Biasa (Awal Training, Q-Table Masih Kosong)

Agent di **(0,0)**, pilih action **Bawah**, sampai di **(1,0)**, reward = **-1**

```
State (s)       = (0,0)
Action (a)      = Bawah
Next State (s') = (1,0)
Reward (R)      = -1

Q lama (0,0, Bawah)    = 0      ← Q-Table masih kosong
max Q(1,0, semua)      = 0      ← state (1,0) juga masih kosong

Q baru = Q lama + α × [R + γ × max Q(s',a') - Q lama]
       = 0 + 0.1 × [-1 + 0.9 × 0 - 0]
       = 0 + 0.1 × [-1 + 0 - 0]
       = 0 + 0.1 × (-1)
       = -0.1

Q-Table update: Q(0,0, Bawah) = 0 → -0.1
```

**Insight**: Di awal, Q-Table hanya belajar dari reward langsung (-1). Nilainya kecil tapi **bukan nol** — agent mulai punya informasi.

---

#### Skenario 2: Agent Nabrak Tembok

Agent di **(0,1)**, pilih action **Bawah**, nabrak tembok **(1,1)**, reward = **-10**, posisi tetap di **(0,1)**

```
State (s)       = (0,1)
Action (a)      = Bawah
Next State (s') = (0,1)    ← tidak bergerak!
Reward (R)      = -10

Q lama (0,1, Bawah)    = 0
max Q(0,1, semua)      = 0

Q baru = 0 + 0.1 × [-10 + 0.9 × 0 - 0]
       = 0 + 0.1 × (-10)
       = -1.0

Q-Table update: Q(0,1, Bawah) = 0 → -1.0
```

**Insight**: Penalty -10 membuat Q-value turun drastis ke -1.0. Agent belajar bahwa "dari (0,1), jangan ke Bawah karena ada tembok!"

---

#### Skenario 3: Agent Pertama Kali Sampai Goal! 🎉

Agent di **(3,4)**, pilih action **Bawah**, sampai di **Goal (4,4)**, reward = **+100**

```
State (s)       = (3,4)
Action (a)      = Bawah
Next State (s') = (4,4) = GOAL!
Reward (R)      = +100

Q lama (3,4, Bawah)    = 0
max Q(4,4, semua)      = 0      ← Goal state, tidak ada langkah lagi

Q baru = 0 + 0.1 × [100 + 0.9 × 0 - 0]
       = 0 + 0.1 × 100
       = 10.0

Q-Table update: Q(3,4, Bawah) = 0 → 10.0
```

**Insight**: Ini momen penting! Untuk pertama kalinya ada Q-value positif yang besar. State (3,4) sekarang "tahu" bahwa Bawah = bagus.

---

#### Skenario 4: Backpropagation of Value (Episode Berikutnya)

Sekarang Q(3,4, Bawah) = 10.0. Agent di **(2,4)**, pilih **Bawah**, sampai di **(3,4)**, reward = **-1**

```
State (s)       = (2,4)
Action (a)      = Bawah
Next State (s') = (3,4)
Reward (R)      = -1

Q lama (2,4, Bawah)    = 0
max Q(3,4, semua)      = 10.0    ← dari Skenario 3!

Q baru = 0 + 0.1 × [-1 + 0.9 × 10.0 - 0]
       = 0 + 0.1 × [-1 + 9.0]
       = 0 + 0.1 × 8.0
       = 0.8

Q-Table update: Q(2,4, Bawah) = 0 → 0.8
```

**Insight**: Nilai dari Goal sudah **merambat mundur** ke (2,4). Meskipun reward langsung = -1, Q-value positif karena ada "potensi masa depan" (max Q = 10.0) yang dipertimbangkan!

---

#### Skenario 5: Setelah Banyak Episode (Nilai Sudah Stabil)

Setelah ratusan episode, misalkan Q-Table sudah terisi:
- Q(3,4, Bawah) = 72.5
- Q(2,3, semua) = [15.2, 30.8, 10.5, **55.3**] ← Kanan tertinggi

Agent di **(2,3)**, pilih **Kanan**, sampai di **(2,4)**, reward = **-1**

```
State (s)       = (2,3)
Action (a)      = Kanan
Next State (s') = (2,4)
Reward (R)      = -1

Q lama (2,3, Kanan)    = 55.3
max Q(2,4, semua)      = misalkan 62.0

Q baru = 55.3 + 0.1 × [-1 + 0.9 × 62.0 - 55.3]
       = 55.3 + 0.1 × [-1 + 55.8 - 55.3]
       = 55.3 + 0.1 × (-0.5)
       = 55.3 + (-0.05)
       = 55.25

Q-Table update: Q(2,3, Kanan) = 55.3 → 55.25
```

**Insight**: Perubahan sangat kecil (hanya -0.05). Ini artinya Q-Table sudah mendekati **convergence** — nilai sudah stabil dan agent sudah belajar!

---

### 📝 Contoh Perhitungan: Kenapa Reward = -1, Bukan 0?

#### Case A: Reward per langkah = -1

Agent mencoba dua rute menuju Goal:

**Rute Pendek (5 langkah):**
```
Langkah 1: (0,0) → (1,0)  reward = -1
Langkah 2: (1,0) → (2,0)  reward = -1
Langkah 3: (2,0) → (2,1)  reward = -1
Langkah 4: (2,1) → (3,1)  reward = -1
Langkah 5: (3,1) → (3,2)  reward = -1
... (lanjut sampai Goal)
Total reward = (-1 × 8) + 100 = 92
```

**Rute Panjang (15 langkah, muter-muter):**
```
Agent muter-muter, 15 langkah baru sampai Goal
Total reward = (-1 × 15) + 100 = 85
```

**Selisih reward: 92 vs 85.** Agent jelas belajar bahwa rute pendek lebih bagus!

#### Case B: Reward per langkah = 0

**Rute Pendek (5 langkah):**
```
Total reward = (0 × 8) + 100 = 100
```

**Rute Panjang (15 langkah):**
```
Total reward = (0 × 15) + 100 = 100
```

**Selisih reward: 100 vs 100.** Sama! Agent TIDAK punya alasan untuk pilih rute pendek.

#### Case B — Efek pada Q-Table Update:

Dengan reward = 0 di awal training (semua Q masih 0):

```
Agent di (0,0), action Bawah, sampai (1,0):

Q baru = 0 + 0.1 × [0 + 0.9 × 0 - 0]
       = 0 + 0.1 × 0
       = 0    ← TETAP NOL! Tidak belajar apa-apa!
```

Dengan reward = -1:

```
Q baru = 0 + 0.1 × [-1 + 0.9 × 0 - 0]
       = 0 + 0.1 × (-1)
       = -0.1  ← Ada update! Agent mulai punya informasi!
```

**Kesimpulan**: Reward = 0 membuat Q-Table **stagnan di awal** — agent buta sampai kebetulan menemukan Goal. Reward = -1 membuat Q-Table **langsung aktif belajar** dari langkah pertama.

---

### 📝 Contoh Perhitungan: Sparse vs Dense Reward

#### Sparse Reward (Hanya reward di Goal)

Peta besar 20×20. Agent mulai random. Kemungkinan sampai Goal secara random sangat kecil.

```
Episode 1:   100 langkah, tidak sampai Goal → Q-Table hanya dapat info dari step penalty
Episode 2:   100 langkah, tidak sampai Goal → sama
...
Episode 500: masih belum pernah sampai Goal → Q-Table hanya punya Q-values negatif
Episode 501: AKHIRNYA sampai Goal! → satu state dekat Goal dapat Q-value positif
Episode 502: harus kebetulan lewat state itu lagi supaya nilai merambat
```

Butuh **sangat banyak episode** karena informasi tentang Goal sangat jarang (sparse).

#### Dengan Step Penalty = -1 (Sedikit Lebih Dense)

```
Episode 1:   100 langkah → SETIAP langkah mengupdate Q-Table
             Agent belajar: "state ini sudah pernah, Q = -0.1"
             Secara tidak langsung, agent belajar menghindari loop

Episode 2:   Agent sudah punya sedikit informasi, bisa menghindari beberapa state
             Explorasi lebih efisien
...
Episode 50:  Agent sampai Goal → Q-value positif langsung merambat ke state-state
             yang sudah punya Q-value negatif → perbandingan jadi jelas
```

**Kesimpulan**: Step penalty -1 bukan hanya untuk efisiensi rute, tapi juga membuat **training lebih cepat** karena setiap langkah memberikan informasi baru ke Q-Table.

---

### 📝 Contoh Perhitungan: Efek Alpha (Learning Rate)

Sama: Agent di (3,4), pilih Bawah, sampai Goal, reward = +100, Q lama = 40.0, max Q(Goal) = 0

#### α = 0.1 (Pelan):
```
Q baru = 40.0 + 0.1 × [100 + 0 - 40.0]
       = 40.0 + 0.1 × 60
       = 40.0 + 6.0
       = 46.0          ← naik 6 poin
```

#### α = 0.5 (Sedang):
```
Q baru = 40.0 + 0.5 × [100 + 0 - 40.0]
       = 40.0 + 0.5 × 60
       = 40.0 + 30.0
       = 70.0          ← naik 30 poin!
```

#### α = 0.9 (Agresif):
```
Q baru = 40.0 + 0.9 × [100 + 0 - 40.0]
       = 40.0 + 0.9 × 60
       = 40.0 + 54.0
       = 94.0          ← naik 54 poin! Hampir langsung percaya
```

**Trade-off**: Alpha besar → cepat belajar, tapi kalau dapat reward yang "kebetulan" bagus/jelek, agent langsung bereaksi berlebihan. Alpha kecil → lambat tapi stabil.

---

### 📝 Contoh Perhitungan: Efek Gamma (Discount Factor)

Agent di (2,4). Pilih Bawah, ke (3,4), reward = -1. Q lama = 0. max Q(3,4) = 72.5. Alpha = 0.1.

#### γ = 0.1 (Tidak Peduli Masa Depan):
```
Q baru = 0 + 0.1 × [-1 + 0.1 × 72.5 - 0]
       = 0 + 0.1 × [-1 + 7.25]
       = 0 + 0.1 × 6.25
       = 0.625
```

#### γ = 0.9 (Peduli Masa Depan):
```
Q baru = 0 + 0.1 × [-1 + 0.9 × 72.5 - 0]
       = 0 + 0.1 × [-1 + 65.25]
       = 0 + 0.1 × 64.25
       = 6.425
```

#### γ = 0.0 (Hanya Peduli Sekarang):
```
Q baru = 0 + 0.1 × [-1 + 0.0 × 72.5 - 0]
       = 0 + 0.1 × [-1 + 0]
       = -0.1
```

**Insight**: Dengan γ = 0, agent cuma lihat reward langsung (-1), tidak peduli bahwa (3,4) dekat Goal. Dengan γ = 0.9, agent "melihat" potensi masa depan sehingga Q-value jauh lebih tinggi.

---

### 📝 Contoh Perhitungan: Epsilon Decay

```
epsilon_decay = 0.995
epsilon_min   = 0.01
epsilon_awal  = 1.0
```

| Episode | Perhitungan | Epsilon | % Explore | % Exploit |
|---------|-------------|---------|-----------|-----------|
| 0 | awal | 1.000 | 100% | 0% |
| 1 | 1.0 × 0.995 | 0.995 | 99.5% | 0.5% |
| 10 | 0.995^10 | 0.951 | 95.1% | 4.9% |
| 50 | 0.995^50 | 0.778 | 77.8% | 22.2% |
| 100 | 0.995^100 | 0.606 | 60.6% | 39.4% |
| 200 | 0.995^200 | 0.367 | 36.7% | 63.3% |
| 500 | 0.995^500 | 0.082 | 8.2% | 91.8% |
| 700 | 0.995^700 | 0.030 | 3.0% | 97.0% |
| 920 | 0.995^920 | 0.010 | 1.0% | 99.0% |
| 921+ | max(0.01, ...) | 0.010 | 1.0% | 99.0% |

**Insight**: Sekitar episode 920, epsilon mencapai epsilon_min (0.01) dan berhenti turun. Dari situ agent 99% exploit, 1% explore.

---

## 4. Alpha (α) — Learning Rate

Alpha menentukan **seberapa besar agent mengubah pendapatnya** berdasarkan pengalaman baru.

### Contoh Perhitungan

Q-value lama = 70, pengalaman baru menunjukkan nilai 90:

**α = 0.1 (belajar pelan):**
```
Q baru = 70 + 0.1 × (90 - 70) = 70 + 2 = 72
```
Hanya naik sedikit. Agent berhati-hati.

**α = 0.9 (belajar cepat):**
```
Q baru = 70 + 0.9 × (90 - 70) = 70 + 18 = 88
```
Naik drastis. Agent langsung percaya pengalaman baru.

### Panduan Memilih Alpha

| Alpha | Sifat | Cocok untuk |
|-------|-------|-------------|
| Kecil (0.1 - 0.3) | Stabil, butuh banyak pengalaman | Environment yang konsisten/tetap |
| Besar (0.7 - 0.9) | Cepat adaptasi, tapi gampang berubah-ubah | Environment yang sering berubah |

**Untuk kasus kita (peta tetap): α = 0.1**

---

## 5. Gamma (γ) — Discount Factor

Gamma menentukan **seberapa pedulinya agent terhadap reward di masa depan**.

### Contoh Perhitungan

Dua pilihan di persimpangan:
- **Kiri**: reward +10 sekarang, tapi setelahnya jalan buntu
- **Kanan**: reward +1 sekarang, tapi setelahnya ada reward +100

**γ = 0.1 (tidak peduli masa depan):**
```
Kiri:  10
Kanan: 1 + 0.1 × 100 = 11
```
Hampir sama. Agent mungkin pilih kiri (reward instan).

**γ = 0.9 (peduli masa depan):**
```
Kiri:  10
Kanan: 1 + 0.9 × 100 = 91
```
Kanan jauh lebih menarik. Agent rela susah sekarang demi masa depan.

### Panduan Memilih Gamma

| Gamma | Sifat | Analogi |
|-------|-------|---------|
| Mendekati 0 | "Yang penting sekarang enak" | Anak kecil yang mau permen sekarang |
| Mendekati 1 | "Rela susah sekarang demi masa depan" | Orang dewasa yang menabung |

**Untuk kasus kita: γ = 0.9** — agent rela jalan beberapa langkah (rugi -1 per langkah) demi sampai Goal (+100).

---

## 6. Kenapa Ada "max" di Rumus Q-Learning?

`max Q(s', a')` artinya: **"Dari state berikutnya, kalau main optimal, berapa nilai terbaik yang bisa didapat?"**

### Contoh

Agent di state B, pindah ke state C. Q-Table di state C:

| Action | Q-value |
|--------|---------|
| Atas | 30 |
| Bawah | 10 |
| Kiri | **50** |
| Kanan | 20 |

**max Q(C, semua action) = 50**

Agent berpikir optimis: "Setelah sampai di C, saya pasti pilih langkah terbaik (kiri, skor 50)."

Inilah mengapa Q-Learning disebut **off-policy** — dia belajar berdasarkan asumsi kebijakan optimal (selalu ambil yang terbaik), bukan berdasarkan apa yang sebenarnya dilakukan.

---

## 7. Backpropagation of Value

Di awal training, Q-Table semua bernilai 0. Nilai menyebar mundur dari Goal ke Start secara bertahap:

```
Episode awal:   Goal → state terdekat mendapat nilai
Episode lanjut: Nilai merambat ke state yang lebih jauh
...
Episode akhir:  Semua state punya Q-value yang berguna
```

### Contoh Perhitungan Bertahap

**Pertama kali sampai Goal dari state E:**
```
Q(E, kanan) = 0 + 0.1 × [100 + 0.9 × 0 - 0] = 10
```

**Episode berikutnya, dari state D ke E:**
```
Q(D, action) = 0 + 0.1 × [-1 + 0.9 × 10 - 0] = 0.8
```

**Episode berikutnya, dari state C ke D:**
```
Q(C, action) = 0 + 0.1 × [-1 + 0.9 × 0.8 - 0] = -0.028
```

Lama-kelamaan, setelah ribuan episode, nilai-nilai ini semakin akurat dan stabil.

---

## 8. Exploration vs Exploitation

### Dilema

- **Exploitation**: Pilih action dengan Q-value tertinggi (aman, tapi mungkin bukan yang terbaik)
- **Exploration**: Coba action random (berisiko, tapi bisa menemukan sesuatu yang lebih baik)

### Epsilon-Greedy Strategy

Gunakan parameter **ε (epsilon)** antara 0-1:

```
if random() < ε → EXPLORATION (pilih action random)
if random() ≥ ε → EXPLOITATION (pilih Q-value tertinggi)
```

### Epsilon Decay

Kurangi epsilon secara bertahap supaya agent berubah dari explorer menjadi exploiter:

```
Awal:   ε = 1.0   → 100% random (belum tahu apa-apa)
Tengah: ε = 0.5   → 50-50 (sudah mulai belajar)
Akhir:  ε = 0.01  → 99% exploit (sudah pintar, sesekali masih coba hal baru)
```

**Rumus decay:**
```python
epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

- `epsilon * epsilon_decay` → kurangi epsilon setiap episode (misal: kalikan 0.995)
- `max(epsilon_min, ...)` → pagar pengaman supaya tidak pernah turun di bawah batas minimum (misal: 0.01)

**Contoh dengan epsilon_decay = 0.995:**
```
Episode 1:    ε = 1.000
Episode 100:  ε ≈ 0.606
Episode 500:  ε ≈ 0.082
Episode 1000: ε ≈ 0.007 → diclamp ke 0.01 (epsilon_min)
```

### Metode Exploration Lain

| Metode | Cara Kerja | Kelebihan | Kekurangan |
|--------|-----------|-----------|------------|
| **Epsilon-Greedy** | Random dengan probabilitas ε | Simpel, mudah diimplementasi | Explore-nya asal random |
| **Softmax/Boltzmann** | Probabilitas berdasarkan Q-value | Explore lebih terarah | Ada parameter tambahan (temperature) |
| **UCB** | Prioritaskan action yang jarang dicoba | Sistematis, tidak ada yang terlupa | Lebih kompleks |
| **Optimistic Init** | Isi Q-Table awal dengan nilai tinggi | Sangat simpel | Hanya efektif di awal |

---

## 9. Hyperparameters — Rangkuman

| Parameter | Simbol | Nilai Kita | Range | Fungsi |
|-----------|--------|-----------|-------|--------|
| Learning Rate | α | 0.1 | 0 - 1 | Kecepatan belajar |
| Discount Factor | γ | 0.9 | 0 - 1 | Kepedulian terhadap masa depan |
| Epsilon (awal) | ε | 1.0 | 0 - 1 | Tingkat exploration awal |
| Epsilon (minimum) | ε_min | 0.01 | 0 - 1 | Batas bawah exploration |
| Epsilon Decay | - | 0.995 | 0 - 1 | Kecepatan transisi explore → exploit |
| Max Steps | - | 100 | > 0 | Batas langkah per episode |
| Episodes | - | 1000 | > 0 | Jumlah sesi latihan |

---

## 10. Alur Training Q-Learning

```
Untuk setiap episode (1 sampai 1000):
│
├── 1. Mulai di posisi START
│
├── 2. Ulangi sampai GOAL atau max_steps:
│   │
│   ├── a. Pilih action (epsilon-greedy)
│   │       → random < ε ? random action : argmax Q-Table
│   │
│   ├── b. Jalankan action di environment
│   │       → dapat: next_state, reward, done
│   │
│   ├── c. Update Q-Table (rumus Q-Learning)
│   │       → Q(s,a) = Q(s,a) + α × [R + γ × max Q(s',a') - Q(s,a)]
│   │
│   └── d. Pindah ke state baru
│           → state = next_state
│
└── 3. Kurangi epsilon (epsilon decay)
        → epsilon = max(epsilon_min, epsilon × epsilon_decay)
```

---

## 11. Environment: Peta Grid 5×5

```
┌────┬────┬────┬────┬────┐
│ S  │    │    │    │    │   S = Start (0,0)
├────┼────┼────┼────┼────┤
│    │ ██ │ ██ │    │    │   ██ = Tembok
├────┼────┼────┼────┼────┤
│    │    │ ██ │    │    │
├────┼────┼────┼────┼────┤
│    │    │    │ ██ │    │
├────┼────┼────┼────┼────┤
│    │    │    │    │ G  │   G = Goal (4,4)
└────┴────┴────┴────┴────┘

Tembok: (1,1), (1,2), (2,2), (3,3)
```

### Reward Structure

| Event | Reward |
|-------|--------|
| Sampai Goal | +100 |
| Langkah biasa | -1 |
| Nabrak tembok / keluar peta | -10 (posisi tidak berubah) |

### Actions

| Action | Kode | Efek |
|--------|------|------|
| Atas | 0 | row - 1 |
| Bawah | 1 | row + 1 |
| Kiri | 2 | col - 1 |
| Kanan | 3 | col + 1 |

---

## 12. Kode Lengkap (Jupyter Notebook)

### Cell 1: Setup Environment

```python
import numpy as np
import random

ROWS = 5
COLS = 5
START = (0, 0)
GOAL = (4, 4)
WALLS = [(1, 1), (1, 2), (2, 2), (3, 3)]
ACTIONS = [0, 1, 2, 3]
ACTION_NAMES = ['Atas', 'Bawah', 'Kiri', 'Kanan']
ACTION_EFFECTS = {
    0: (-1, 0),   # Atas
    1: (1, 0),    # Bawah
    2: (0, -1),   # Kiri
    3: (0, 1),    # Kanan
}
```

### Cell 2: Visualisasi Peta

```python
def show_map(agent_pos=None):
    symbols = {
        'start': '🟢', 'goal': '🏁',
        'wall': '⬛', 'empty': '⬜', 'agent': '🤖',
    }
    print("Peta Environment:")
    print("─" * 22)
    for r in range(ROWS):
        row_str = "│"
        for c in range(COLS):
            pos = (r, c)
            if agent_pos and pos == agent_pos:
                row_str += f" {symbols['agent']} │"
            elif pos == START:
                row_str += f" {symbols['start']} │"
            elif pos == GOAL:
                row_str += f" {symbols['goal']} │"
            elif pos in WALLS:
                row_str += f" {symbols['wall']} │"
            else:
                row_str += f" {symbols['empty']} │"
        print(row_str)
    print("─" * 22)

show_map()
```

### Cell 3: Fungsi Step

```python
def step(state, action):
    row, col = state
    d_row, d_col = ACTION_EFFECTS[action]
    new_row = row + d_row
    new_col = col + d_col

    if new_row < 0 or new_row >= ROWS or new_col < 0 or new_col >= COLS:
        return state, -10, False

    if (new_row, new_col) in WALLS:
        return state, -10, False

    new_state = (new_row, new_col)
    if new_state == GOAL:
        return new_state, 100, True

    return new_state, -1, False
```

### Cell 4: Inisialisasi Q-Table

```python
q_table = np.zeros((ROWS, COLS, len(ACTIONS)))
print(f"Q-Table shape: {q_table.shape}")
# Artinya: 5 baris × 5 kolom × 4 action = 100 sel
```

### Cell 5: Epsilon-Greedy

```python
def choose_action(state, q_table, epsilon):
    row, col = state
    if random.random() < epsilon:
        return random.choice(ACTIONS)     # EXPLORE
    else:
        return np.argmax(q_table[row, col])  # EXPLOIT
```

### Cell 6: Training Loop

```python
alpha = 0.1
gamma = 0.9
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
max_steps = 100
episodes = 1000

q_table = np.zeros((ROWS, COLS, len(ACTIONS)))
reward_history = []
steps_history = []
epsilon_history = []

for episode in range(episodes):
    state = START
    total_reward = 0

    for step_count in range(max_steps):
        action = choose_action(state, q_table, epsilon)
        next_state, reward, done = step(state, action)

        row, col = state
        next_row, next_col = next_state
        old_q = q_table[row, col, action]
        max_next_q = np.max(q_table[next_row, next_col])
        new_q = old_q + alpha * (reward + gamma * max_next_q - old_q)
        q_table[row, col, action] = new_q

        state = next_state
        total_reward += reward
        if done:
            break

    reward_history.append(total_reward)
    steps_history.append(step_count + 1)
    epsilon_history.append(epsilon)
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    if (episode + 1) % 100 == 0:
        avg_reward = np.mean(reward_history[-100:])
        avg_steps = np.mean(steps_history[-100:])
        print(f"Episode {episode+1:4d} | "
              f"Avg Reward: {avg_reward:7.1f} | "
              f"Avg Steps: {avg_steps:5.1f} | "
              f"Epsilon: {epsilon:.3f}")

print("Training selesai!")
```

### Cell 7: Visualisasi Training

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(18, 4))

axes[0].plot(reward_history, alpha=0.3, color='blue', label='Per episode')
window = 50
avg_rewards = [np.mean(reward_history[max(0,i-window):i+1]) for i in range(len(reward_history))]
axes[0].plot(avg_rewards, color='red', linewidth=2, label=f'Rata-rata ({window} ep)')
axes[0].set_title('Total Reward per Episode')
axes[0].set_xlabel('Episode')
axes[0].set_ylabel('Total Reward')
axes[0].legend()

axes[1].plot(steps_history, alpha=0.3, color='green', label='Per episode')
avg_steps_plot = [np.mean(steps_history[max(0,i-window):i+1]) for i in range(len(steps_history))]
axes[1].plot(avg_steps_plot, color='red', linewidth=2, label=f'Rata-rata ({window} ep)')
axes[1].set_title('Jumlah Langkah per Episode')
axes[1].set_xlabel('Episode')
axes[1].set_ylabel('Steps')
axes[1].legend()

axes[2].plot(epsilon_history, color='orange', linewidth=2)
axes[2].set_title('Epsilon Decay')
axes[2].set_xlabel('Episode')
axes[2].set_ylabel('Epsilon')

plt.tight_layout()
plt.show()
```

### Cell 8: Test Agent

```python
def test_agent(q_table, show_detail=True):
    state = START
    path = [state]
    total_reward = 0

    for step_count in range(max_steps):
        row, col = state
        action = np.argmax(q_table[row, col])
        next_state, reward, done = step(state, action)
        total_reward += reward

        if show_detail:
            print(f"Step {step_count+1}: ({state[0]},{state[1]}) "
                  f"--{ACTION_NAMES[action]}--> ({next_state[0]},{next_state[1]}) "
                  f"| Reward: {reward}")

        state = next_state
        path.append(state)
        if done:
            break

    if show_detail:
        print(f"\nSampai Goal dalam {step_count+1} langkah!")
        print(f"Total Reward: {total_reward}")
        print(f"Rute: {' → '.join([str(p) for p in path])}")

    return path, total_reward

path, total_reward = test_agent(q_table)
```

### Cell 9: Visualisasi Rute

```python
def show_route(path):
    grid = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            if (r, c) == GOAL:
                row.append('🏁')
            elif (r, c) in WALLS:
                row.append('⬛')
            else:
                row.append('⬜')
        grid.append(row)

    step_emojis = ['🟢','①','②','③','④','⑤','⑥','⑦','⑧','⑨','⑩',
                   '⑪','⑫','⑬','⑭','⑮','⑯','⑰','⑱','⑲','⑳']

    for i, pos in enumerate(path):
        r, c = pos
        if pos == GOAL:
            grid[r][c] = '🏁'
        elif i < len(step_emojis):
            grid[r][c] = step_emojis[i]

    print("─" * 22)
    for r in range(ROWS):
        row_str = "│"
        for c in range(COLS):
            row_str += f" {grid[r][c]} │"
        print(row_str)
    print("─" * 22)
    print(f"Total: {len(path)-1} langkah")

path, _ = test_agent(q_table, show_detail=False)
show_route(path)
```

---

## 13. Glossary (Istilah Penting)

| Istilah | Arti |
|---------|------|
| **Agent** | Entitas yang belajar dan mengambil keputusan |
| **Environment** | Dunia tempat agent berinteraksi |
| **State** | Kondisi/posisi agent saat ini |
| **Action** | Pilihan yang bisa diambil agent |
| **Reward** | Feedback numerik dari environment |
| **Episode** | Satu sesi lengkap dari start sampai goal (atau max steps) |
| **Q-Table** | Tabel penyimpan nilai pengalaman (State × Action) |
| **Q-Value** | Nilai ekspektasi reward untuk kombinasi state-action tertentu |
| **Policy** | Strategi agent dalam memilih action |
| **Greedy Policy** | Selalu pilih action dengan Q-value tertinggi |
| **Epsilon-Greedy** | Kadang random (explore), kadang greedy (exploit) |
| **Exploration** | Mencoba action baru/random |
| **Exploitation** | Menggunakan pengetahuan yang sudah ada |
| **Learning Rate (α)** | Kecepatan agent memperbarui pengetahuan |
| **Discount Factor (γ)** | Seberapa penting reward masa depan |
| **Epsilon Decay** | Proses mengurangi epsilon secara bertahap |
| **Reward Shaping** | Proses mendesain sistem reward |
| **Reward Hacking** | Agent menemukan cara curang untuk memaksimalkan reward |
| **Backpropagation of Value** | Proses Q-value merambat mundur dari goal ke start |
| **Off-policy** | Belajar dari kebijakan optimal, bukan dari apa yang sebenarnya dilakukan |
| **Convergence** | Saat Q-Table sudah stabil dan agent sudah belajar |
| **Hyperparameter** | Parameter yang diatur manual sebelum training (α, γ, ε, dll) |

---

## 14. Tips & Best Practices

1. **Mulai dari environment kecil** — Debug lebih mudah di grid 5×5 daripada 100×100
2. **Desain reward sesimpel mungkin** — Tambah kompleksitas hanya kalau diperlukan
3. **Monitor training** — Plot reward dan steps per episode untuk memastikan agent belajar
4. **Eksperimen hyperparameter** — Coba berbagai nilai α, γ, ε untuk melihat efeknya
5. **Periksa Q-Table setelah training** — Pastikan panah/action terbaik masuk akal secara visual
6. **Test agent tanpa exploration** — Setelah training, set ε = 0 untuk lihat performa sebenarnya
7. **Gunakan seed untuk reproducibility** — `random.seed(42)` dan `np.random.seed(42)` untuk hasil yang bisa direproduksi

---

## 15. Referensi Lanjutan

Setelah memahami Q-Learning dasar, topik-topik berikut bisa dipelajari:

- **SARSA** — Alternatif Q-Learning yang on-policy
- **Deep Q-Network (DQN)** — Q-Learning dengan neural network (untuk state space yang besar)
- **Double DQN** — Mengatasi overestimation di DQN
- **Policy Gradient** — Langsung belajar policy tanpa Q-Table
- **Actor-Critic** — Kombinasi value-based dan policy-based
- **Multi-Agent RL** — Beberapa agent belajar bersamaan
- **OpenAI Gymnasium** — Library standar untuk environment RL
