"""步驟 3：判斷線索屬於哪一類新聞，用來決定要附上哪一張查證清單。"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from .prepare import DESKS
from .config import SECOND_AT, CLASSIFIER_C

# 我依 5W1H 和一般查證原則整理的第一版清單。正式使用要由資深編輯審訂。
CHECKLIST = {
    "政治外交": ["發言者的職稱與原話，附上影片或逐字稿", "被點名的另一方是否回應", "法案或政策目前走到哪個程序"],
    "財經": ["數字的單位、期間與比較基準（年增或月增）", "公司公告或主管機關文件", "是否有利害關係人的說法"],
    "社會法治": ["當事人身分是否可公開，是否涉及未成年", "目前是嫌疑、起訴還是判決", "警方或檢方的正式說法"],
    "災難事故": ["傷亡人數的來源與統計時間", "發生的精確時間與地點", "事故原因是否已由主管機關認定", "疏散、停課、交通管制的正式公告"],
    "科技": ["資料是論文、產品發表還是公司宣稱", "有沒有第三方驗證", "影響範圍與上市時間"],
    "體育": ["比分與紀錄的官方來源", "賽事名稱、輪次與日期", "傷勢是否由球團確認"],
    "健康": ["研究對象、人數與限制", "衛生主管機關的說法", "避免讓讀者誤以為是醫療建議"],
    "文化娛樂": ["當事人或經紀公司是否回應", "活動時間、地點與票務", "照片與影片的授權"],
}


class DeskClassifier:
    """句向量 + 每類一個邏輯迴歸。一則新聞可以同時屬於多類。"""

    def __init__(self, embedder):
        self.embedder = embedder
        self.labels = MultiLabelBinarizer(classes=list(DESKS))

    def fit(self, titles, desks):
        y = self.labels.fit_transform(desks)
        base = LogisticRegression(C=CLASSIFIER_C, class_weight="balanced", max_iter=2000)
        self.model = OneVsRestClassifier(base).fit(self.embedder.encode(list(titles)), y)
        return self

    def predict_proba(self, texts):
        if hasattr(self, "weights"):
            from scipy.special import expit
            return expit(self.embedder.encode(list(texts)) @ self.weights.T + self.bias)
        return self.model.predict_proba(self.embedder.encode(list(texts)))

    def top(self, text, second_at=SECOND_AT):
        """回傳 [(類別, 信心)]。第二名也有一定信心時一併給出，寧可多一張查證清單，也不要漏掉。"""
        p = self.predict_proba([text])[0]
        first, second = np.argsort(-p)[:2]
        chosen = [first] + ([second] if p[second] >= second_at else [])
        return [(str(self.labels.classes_[i]), round(float(p[i]), 2)) for i in chosen]
