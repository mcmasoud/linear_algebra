from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("             تحلیل امبدینگ متون و شباهت معنایی             ")
print("=" * 65)


docs = [
    "الگوریتم‌های یادگیری عمیق نقش مهمی در تحلیل داده‌های متنی دارند",
    "مدل‌های هوش مصنوعی توانایی پردازش و درک زبان طبیعی را دارا هستند",
    "دستور پخت کیک شکلاتی خانگی بسیار ساده و سریع است",
    "شبکه‌های عصبی برای پیش‌بینی و تحلیل داد‌ه‌ها استفاده می‌شوند",
]

# روش اول: TF-IDF
tfidf_vec = TfidfVectorizer()
matrix_tfidf = tfidf_vec.fit_transform(docs).toarray()

# روش دوم: امبدینگ دستی مبتنی بر طول و تعداد کلمات
matrix_features = []
for doc in docs:
    words = doc.split()
    matrix_features.append([len(words), len(doc)])

# روش سوم: ماتریس امبدینگ دلخواه (Custom Weights Matrix)
matrix_custom = [
    [0.92, 0.88, 0.10, 0.05],
    [0.85, 0.90, 0.12, 0.08],
    [0.02, 0.05, 0.95, 0.90],
    [0.88, 0.82, 0.15, 0.10],
]

print("۱. ماتریس‌های اولیه با موفقیت ساخته شدند.")
print(f"-> ابعاد TF-IDF: {len(matrix_tfidf)}x{len(matrix_tfidf[0])}")
print(
    f"-> ابعاد Feature Matrix: {len(matrix_features)}x{len(matrix_features[0])}"
)
print(
    f"-> ابعاد Custom Matrix: {len(matrix_custom)}x{len(matrix_custom[0])}"
)
print("=" * 65)


svd = TruncatedSVD(n_components=2, random_state=42)

reduced_tfidf = svd.fit_transform(matrix_tfidf)
reduced_features = svd.fit_transform(matrix_features)
reduced_custom = svd.fit_transform(matrix_custom)

print("الف) کاهش بعد به روش SVD انجام شد:")
print(f"-> ابعاد جدید TF-IDF: {reduced_tfidf.shape}")
print(f"-> ابعاد جدید Features: {reduced_features.shape}")
print(f"-> ابعاد جدید Custom: {reduced_custom.shape}")
print("=" * 65)


sim_tfidf = cosine_similarity([reduced_tfidf[0]], [reduced_tfidf[1]])[0][0]
sim_features = cosine_similarity([reduced_features[0]], [reduced_features[1]])[
    0
][0]
sim_custom = cosine_similarity([reduced_custom[0]], [reduced_custom[1]])[0][0]

print("ب) محاسبه شباهت معنایی بین جمله ۱ و جمله ۲ (پس از SVD):")
print(f"-> شباهت در روش TF-IDF:   {sim_tfidf:.4f}")
print(f"-> شباهت در روش Features: {sim_features:.4f}")
print(f"-> شباهت در روش Custom:   {sim_custom:.4f}")