import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# 1. データ読み込み
# =========================
train_df = pd.read_csv("bootcamp課題３＿各種データ - 学習用データ.csv")
valid_df = pd.read_csv("bootcamp課題３＿各種データ - 検証用データ.csv")

# 入力とラベル
X_train = train_df["概要文"].astype(str)
y_train = train_df["業界"].astype(str)

X_valid = valid_df["概要文"].astype(str)
y_valid = valid_df["業界"].astype(str)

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
# 4. 予測
# =========================
y_pred = model.predict(X_valid)

# =========================
# 5. 評価
# =========================
accuracy = accuracy_score(y_valid, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_valid, y_pred))

# =========================
# 6. 正誤表CSVの作成
# =========================
result_df = valid_df.copy()
result_df["正解業界"] = y_valid.values
result_df["予測業界"] = y_pred
result_df["判定"] = (result_df["正解業界"] == result_df["予測業界"]).map({
    True: "正解",
    False: "不正解"
})

result_df.to_csv("prediction_results.csv", index=False, encoding="utf-8-sig")

# =========================
# 7. ラベル付き混同行列CSV（件数）
#    行：正解ラベル
#    列：予測ラベル
# =========================
labels = sorted(list(set(y_train) | set(y_valid)))

cm = confusion_matrix(y_valid, y_pred, labels=labels)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)
cm_df.index.name = "正解\\予測"
cm_df.to_csv("confusion_matrix.csv", encoding="utf-8-sig")

# =========================
# 8. ラベル付き混同行列CSV（割合）
#    各行を100%として割合化
# =========================
cm_ratio_df = cm_df.div(cm_df.sum(axis=1), axis=0).fillna(0)
cm_ratio_df.to_csv("confusion_matrix_ratio.csv", encoding="utf-8-sig")

# =========================
# 9. 80%超の確認メッセージ
# =========================
if accuracy > 0.8:
    print(f"\n正答率は80%を超えています: {accuracy * 100:.2f}%")
else:
    print(f"\n正答率は80%以下です: {accuracy * 100:.2f}%")

print("\n出力ファイル:")
print("- prediction_results.csv")
print("- confusion_matrix.csv")
print("- confusion_matrix_ratio.csv")

# =========================
# 10. 予測関数
# =========================
def predict_industry(text):
    return model.predict([text])[0]

sample_text = "介護サービスやデイサービス施設を運営"
print("\nSample Prediction:", predict_industry(sample_text))