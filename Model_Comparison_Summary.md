# สรุปเปรียบเทียบผลโมเดล — Brain Tumor Classification

โปรเจกต์จำแนกเนื้องอกในสมองจากภาพ MRI พร้อม Grad-CAM visualization
สรุปนี้ดึงผลจาก output จริงในแต่ละ notebook

---

## ตารางเปรียบเทียบทุกโมเดล

| โมเดล | Notebook | Epochs ที่รัน | Train Acc | Val Acc | สถานะ |
|---|---|:---:|:---:|:---:|---|
| EfficientNetB3 (baseline) | `02.0 Train Model` | 10 | 0.94 | 1.00* | ทดลองสั้น (val set เล็ก ผลไม่น่าเชื่อถือ) |
| EfficientNetB3 (standardize) | `02.1 Train Model (Standardization)` | 10 | 0.56 | 0.63 | เทรนไม่ลง (underfit) |
| **EfficientNetB0** | `02.2 ... efficientNetB0` | **3 / 10** | 0.24 | 0.25 | ❌ ยังเทรนไม่เสร็จ (หยุดกลางคัน) |
| ResNet50 | `02.2 ... ResNet50` | 30 | 0.69 | 0.63 | เทรนจบ แต่ผลไม่ดี |
| VGG-19 | `02.2 ... edit VVG-19` | ~47 (หลายรอบ) | 0.84 | สูง | เทรนได้ดีที่สุดในกลุ่มทดลอง |
| VGG-19 (cont1, start epoch 23) | `02.2 ... edit VVG-19 cont1` | 0 | — | — | ⚠️ ไฟล์ว่าง / ยังไม่รัน |

\* val_accuracy = 1.00 เกิดจาก validation batch ขนาดเล็กมาก ไม่สะท้อนผลจริง

---

## โมเดลสุดท้ายที่ใช้ประเมินผล (Final Model)

ไฟล์ `03.0 Evaluation` และ `03.1 Evaluation` โหลดโมเดลตัวเดียวกัน:

```
best_models/model_epoch_50_20241026-084257.keras   (เทรนครบ 50 epochs)
```

**ผลบน Test Set (972 รูป):**

| Metric | ค่า |
|---|:---:|
| **Test Accuracy** | **0.909 (≈ 91%)** |
| Precision (weighted) | 0.92 |
| Recall (weighted) | 0.91 |
| F1-score (weighted) | 0.91 |
| Macro avg (P / R / F1) | 0.92 / 0.91 / 0.91 |

Training history: train acc 0.879, val acc 0.910
> โมเดลนี้สอดคล้องกับบทความ Medium เรื่อง VGG-19 ของผู้เขียน — เป็นโมเดลที่เทรนเสร็จสมบูรณ์และให้ผลดีที่สุด

---

## 🔎 หมายเหตุ: ทำไม EfficientNetB0 ถึงเทรนไม่สำเร็จ

EfficientNetB0 หยุดที่ 3/10 epochs เพราะ **ไม่เรียนรู้เลย** ไม่ใช่แค่ผลไม่ดี

**แนวโน้มตอนเทรน (ค้างที่ระดับเดามั่ว):**

| Epoch | Accuracy | Loss |
|:---:|:---:|:---:|
| 1 | 0.2395 | 1.391 |
| 2 | 0.2188 | 1.376 |
| 3 | 0.2345 | 1.389 |

- Accuracy ค้าง ~0.22–0.24 ≈ **1/4 = การเดามั่ว** (มี 4 คลาส)
- Loss ค้าง ~1.386 = `ln(4)` พอดี → โมเดลทายแบบ uniform ไม่เรียนรู้อะไรเลย

**สาเหตุที่แท้จริง — preprocessing ผิดสำหรับ EfficientNet:**

```python
train_datagen = ImageDataGenerator(rescale=1./255)   # normalize เป็น [0,1]
base_model = EfficientNetB0(weights='imagenet', include_top=False, ...)
base_model.trainable = False                          # freeze backbone
```

EfficientNet ของ Keras มีเลเยอร์ normalization ฝังในตัวโมเดล และคาดหวัง input เป็น **pixel ดิบ [0, 255]** (ต้องใช้ `efficientnet.preprocess_input` ไม่ใช่ `÷255`) เมื่อป้อนภาพ [0,1] เข้าไป:

1. เลเยอร์ normalization ภายในหักลบ/หารซ้ำ → feature เกือบเป็นศูนย์
2. backbone ถูก freeze (`trainable=False`) → BatchNorm ใช้สถิติ ImageNet ที่ไม่ตรงกับ input → output เพี้ยน
3. head เรียนรู้ไม่ได้ → ค้างที่ระดับเดา 25%

> **ทำไม VGG-19 / ResNet50 เทรนได้ แต่ EfficientNet ไม่ได้:** VGG-19 และ ResNet50 ไม่มี normalization ฝังในตัวโมเดล การใช้ `rescale=1./255` จึงยังพอเทรนได้ แต่กับ EfficientNet เป็นกับดักที่รู้จักกันดี (documented gotcha)

**วิธีแก้ (ถ้าจะกลับมาเทรน):** เอา `rescale=1./255` ออกสำหรับ EfficientNet แล้วส่งภาพ [0,255] ผ่าน `preprocess_input` แทน (หรือปล่อยให้เลเยอร์ในตัวโมเดลจัดการ)

---

## สรุปภาพรวม

- ✅ **โมเดลที่ใช้จริง / เทรนเสร็จ:** โมเดล 50 epochs → **~91% accuracy** (ตระกูล VGG-19)
- ❌ **ยังเทรนไม่เสร็จ:** EfficientNetB0 (3/10 epochs), VGG-19 cont1 (ไฟล์ว่าง)
- 🔬 **โมเดลทดลองเทียบ:** EfficientNetB3, ResNet50 — เทรนจบแต่ผลไม่ดีเท่า

---

## Pipeline ของโปรเจกต์

1. `01 Data Preprocess (Cropped resized)` — crop / resize ภาพ MRI
2. `02.x Train Model` — เทรนและเปรียบเทียบสถาปัตยกรรม (EfficientNetB0/B3, ResNet50, VGG-19)
3. `03.x Evaluation` — ประเมินผลบน test set
4. `04.0 Grad-CAM` — visualize บริเวณที่โมเดลให้ความสนใจ
