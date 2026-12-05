# DigitCanvas

تطبيق Streamlit محلي مبني على معمل **Day 04 — Part 07**. ارسم رقم من 0 لـ9 بالماوس أو باللمس. تبويب **Classify** بيخمّن الرقم، وتبويب **Autoencoder** بيعيد بناء رسمتك ويخلّيك تجرّب المزج بين رسمتين.

## شغّله على Windows

افتح PowerShell جوه فولدر `handwritten-digit-recognition`. الأوامر دي بتستخدم Python 3.12 وبتشغّل التطبيق على جهازك.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

افتح `http://127.0.0.1:8501` لو المتصفح ما اتفتحش تلقائي. أول 3 أوامر للتجهيز أول مرة. بعد كده شغّل آخر أمر بس من فولدر المشروع. عشان تقفل التطبيق، اضغط `Ctrl+C` في نفس التيرمنال.

على macOS أو Linux، استخدم `python3.12 -m venv .venv` لإنشاء البيئة و`.venv/bin/python` مع أوامر `pip install -r requirements.txt` و`streamlit run app.py --server.address 127.0.0.1`.

لو ويندوز منع تحميل PyTorch برسالة `WinError 4551`، جرّب نسخة الـCPU في البيئة الجديدة بالأوامر اللي فوق. لو المنع استمر، استخدم بيئة تشغيل معتمدة من مسؤول الجهاز. [دليل تثبيت PyTorch](https://pytorch.org/get-started/locally/).

## حط أوزان المعمل

انسخ `digit_classifier.pth` اللي حفظته في المعمل جنب `app.py` واعمل Refresh. غيّر مسار المثال للمكان اللي حفظت فيه الملف عندك.

```powershell
Copy-Item -LiteralPath 'C:\path\to\lab\digit_classifier.pth' -Destination .\digit_classifier.pth
```

لو الملف اتفقد ولسه جلسة المعمل مفتوحة، شغّل خلية الحفظ بعد استرجاع `best_state`. لو الجلسة قفلت، أعد تشغيل التدريب وخلية الحفظ في الـnotebook. لو بتستخدم Colab، نزّل الملف من لوحة **Files** الأول. الـcheckpoint فيه `model_state` و`input_features=64` و`num_classes=10` و`normalization_divisor=16` و`class_names` و`best_epoch`.

لو الملف غايب، لوحة الرسم تشتغل وزر **Predict** يتفعّل بعد إضافة الأوزان. ملف الأوزان مستبعد من Git في `.gitignore`، فكل نسخة من المشروع بتحتاج نسخة محلية من أوزان المعمل.

## استخدم التطبيق وعدّل عليه

- **Autoencoder → Reconstruct** بيعرض الرسم اللي دخل للنموذج، وإعادة البناء، وخريطة الفرق. كل ما قيمة **MSE** تصغر، كل ما البكسلات الناتجة تبقى أقرب للرسم اللي دخل للنموذج.
- **Autoencoder → Blend** بيخلّيك ترسم A وB وتحدد نسبة المزج بالسلايدر. النسبة بتتطبّق على التمثيلين اللي كل واحد فيهم 8 قيم. عند 0% بتشوف إعادة بناء A، وعند 100% بتشوف إعادة بناء B.
- **All scores and 8 × 8 model input** بتفتح معاينة شكل الرقم اللي دخل للنموذج واحتمالات العشر فئات.
- `app.py` فيه الواجهة والنتائج. `drawing_pad.py` وفولدر `drawing_pad/` فيهم لوحة الرسم. `preprocessing.py` بيوسّط الرسم ويصغّره لشبكة رمادية 8×8 بقيم من 0 إلى 16.
- `digit_model.py` فيه نفس طبقات `DigitClassifier` بتاعة المعمل وتحميل الأوزان. قبل التوقع، الـ64 قيمة بتتقسم على 16، وبعده `softmax` بيحوّل مخرجات النموذج لاحتمالات.
- التطبيق بيحمّل النموذج على CPU وبيحتفظ بيه بين مرات تحديث الواجهة. `eval()` بيثبّت سلوك BatchNorm وبيقفّل Dropout، و`inference_mode()` بيوقّف تتبّع العمليات المطلوبة للتدريب. احتمالات الصورة الواحدة بتعبّر عن مخرجات النموذج للصورة دي، ودقة النموذج بتتقاس على مجموعة اختبار منفصلة.

مراجع [لوحات Streamlit التفاعلية](https://docs.streamlit.io/develop/concepts/custom-components/components-v2/mount) و[تحميل أوزان PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.load.html).

## درّب الـAutoencoder لو ملف الأوزان مش موجود

من فولدر المشروع، بعد تثبيت `requirements.txt`، شغّل الأمر ده مرة واحدة. هيحفظ `autoencoder.pth` جنب `app.py` من تدريب على CPU لمدة 50 epoch باستخدام نفس بنية الموديل وتقسيمة بيانات المعمل. الملف مستبعد من Git زي ملف الـClassifier. [بيانات Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

```powershell
.\.venv\Scripts\python.exe train_autoencoder.py
```

لو عندك أوزان من جلسة النوتبوك وحابب تستخدمها، احفظها في فولدر التطبيق من خلية بعد انتهاء التدريب. استخدم الخطوة دي لما `autoencoder.pth` يكون غير موجود، أو غيّر الاسم لو عايز تحتفظ بالملفين.

```python
torch.save(
    {"model_state": autoencoder.state_dict(), "normalization_divisor": 16},
    "autoencoder.pth",
)
```

## شغّل الاختبارات

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

الاختبارات بتغطي تجهيز الرسم، تحميل أوزان النموذجين، ترتيب احتمالات التصنيف، ونقط البداية والنهاية في المزج. أوزان الاختبار مؤقتة عشان تختبر سلوك الكود بمعزل عن تدريب المعمل.
