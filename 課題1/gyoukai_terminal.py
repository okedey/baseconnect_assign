import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

# =========================
# 1. データ読み込み
# =========================
train_df = pd.read_csv("bootcamp課題３＿各種データ - 学習用データ.csv")

# 入力とラベル
X_train = train_df["概要文"].astype(str)
y_train = train_df["業界"].astype(str)


# =========================
# 2. モデル構築
# =========================
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True
    )),
    ("clf", LinearSVC(C=1.0))
])

# =========================
# 3. 学習
# =========================
model.fit(X_train, y_train)

# =========================
# 4. 予測関数
# =========================
def predict_industry(text):
    return model.predict([text])[0]

# =========================
# 5. コマンドライン入力
# =========================
print("概要文を入力してください。")
print("終了する場合は exit または quit を入力してください。")

while True:
    text = input("概要文 > ").strip()

    if text.lower() in ["exit", "quit"]:
        print("終了します。")
        break

    if not text:
        print("概要文を入力してください。")
        continue

    prediction = predict_industry(text)
    print("予測業界:", prediction)