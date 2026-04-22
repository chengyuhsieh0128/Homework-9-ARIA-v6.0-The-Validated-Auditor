# 第 9 週作業：ARIA v6.0 — 經驗證的稽核員

**課程：** 臺大遙測與空間資訊分析與應用  
**授課教師：** 蘇文瑞教授  
**作業名稱：** 第 9 週作業  
**繳交期限：** 請見 NTUCool（通常為上課後 1 週）  
**案例研究：** 臺灣馬太鞍堰塞湖

---

## 作業概述

本週你將從第 8 週的探索式變異檢測，進一步進入**經驗證的定量評估**。ARIA v6.0（Automated Remote Imaging Auditor, v6.0）是你本週建立專業級災害影響報告的工作框架，要求你提供完整的精度指標與信心界限。

**主要繳交成果：** 一份 Jupyter notebook 與 markdown 報告，內容需整合：
- 多光譜變異檢測（ΔNDVI、ΔNDWI、ΔBSI）
- 以 F1-score 進行門檻值最佳化
- 混淆矩陣與精度指標
- 用於作業決策的信心分區
- 與第 8 週目擊式影響表（Eyewitness Impact Table）的比較

---

## 核心要求（7 項任務）

### Task 1：定量變異檢測（20%）

**必做：使用 SCL（Scene Classification Layer）進行雲遮罩**

在進行任何指數計算之前，你**必須**先完成雲遮罩，避免出現「假性水體（phantom water）」假象：

1. **實作 `stream_scl()` 函式**，載入並套用 Scene Classification Layer 遮罩：
   - `SCL_CLEAR_CLASSES = [2, 4, 5, 6, 7, 11]`
   - 從 Sentinel-2 L2A 產品載入 SCL 波段
   - 為各時相建立二值遮罩：`valid_pre`、`valid_mid`、`valid_post`，供個別視覺化使用
   - 建立**交集遮罩 `valid`** = `valid_pre ∩ valid_mid ∩ valid_post`，供差值圖計算使用

2. **動機：** 若沒有做雲遮罩，雲與雲影會在 NDWI 中產生錯誤的「水體」訊號，也就是所謂的「假性水體」問題，進而高估淹水範圍。這個比較將成為後續成果的一部分（見 Task 4 更新要求）。

3. **將遮罩套用到所有指數：** 完成 NDVI、NDWI、BSI 計算後，必須先套用交集遮罩 `valid`，再進行後續分析。

---

請分別對 **Pre→Mid** 與 **Pre→Post** 計算下列三種標準化差異指數：

1. **標準化植生指數（NDVI）**
   $$\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$$
   - 分別計算 Pre、Mid、Post
   - 儲存為 `ndvi_pre`、`ndvi_mid`、`ndvi_post`

2. **標準化水體指數（NDWI）**
   $$\text{NDWI} = \frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}$$
   - 用於偵測淹水與水體範圍
   - 儲存為 `ndwi_pre`、`ndwi_mid`、`ndwi_post`

3. **裸土指數（BSI）**
   $$\text{BSI} = \frac{(\text{SWIR} + \text{Red}) - (\text{NIR} + \text{Blue})}{(\text{SWIR} + \text{Red}) + (\text{NIR} + \text{Blue})}$$
   - 用於偵測裸露土壤與土石堆積
   - 儲存為 `bsi_pre`、`bsi_mid`、`bsi_post`

**請計算差值：**
- $\Delta\text{NDVI} = \text{NDVI}_{\text{Mid or Post}} - \text{NDVI}_{\text{Pre}}$
- $\Delta\text{NDWI} = \text{NDWI}_{\text{Mid or Post}} - \text{NDWI}_{\text{Pre}}$
- $\Delta\text{BSI} = \text{BSI}_{\text{Mid or Post}} - \text{BSI}_{\text{Pre}}$

**定義兩個分析用邊界框：**
- **`MATAIAN_BBOX`（區域尺度）**：`BBOX_WEST/SOUTH/EAST/NORTH`，用於完整研究區背景與視覺化
- **`LAKE_BBOX_LONLAT`（聚焦尺度）**：`[121.27, 23.68, 121.32, 23.72]`，用於湖區精度評估
  - 視覺化情境請使用 `MATAIAN_BBOX`
  - 驗證點抽樣與局部精度指標計算請使用 `LAKE_BBOX_LONLAT`

**繳交成果：**
- 2×2 子圖（ΔNDVI Pre→Mid、ΔNDVI Pre→Post、ΔNDWI、ΔBSI），附 colorbar
- 各差值圖層 min / mean / max 統計表
- 程式中明確定義並正確使用 `MATAIAN_BBOX` 與 `LAKE_BBOX_LONLAT`

---

### Task 2：門檻值最佳化（20%）

至少測試 **5 個不同門檻值**，找出最佳變異檢測分界。

**步驟：**

1. 定義要測試的門檻值（例如 ΔNDVI 使用 `-0.10`、`-0.20`、`-0.30`、`-0.40`、`-0.50`）
2. 對每個門檻值：
   - 將像素分類：若 $\Delta\text{NDVI} < \text{threshold}$ 則視為 Change，否則為 No Change
   - 使用老師提供的 `validation_points.geojson` 評估預測結果  
     （註：這 60 個點已由授課教師利用 Google Earth Pro 高解析度影像、NCDR 報告與 Sentinel-2 影像判釋修正。）
   - 計算：**F1-score**、**PA（Producer's Accuracy）**、**UA（User's Accuracy）**
3. 繪製門檻值與指標的關係圖（同圖呈現 F1、PA、UA）
4. **依 F1-score 最高值選出最佳門檻**（或依課堂要求，選取 PA / UA 較平衡者）

**繳交成果：**
- 折線圖：threshold（x 軸）對 F1 / PA / UA（y 軸，三條線）
- 表格：每個 threshold 的 TP、FP、TN、FN、F1、PA、UA
- 說明句：`Best threshold is X with F1 = Y because...`

---

### Task 3：混淆矩陣與精度評估（20%）

使用 **Task 2 找出的最佳門檻值** 與老師提供的 `validation_points.geojson`：

1. **建立 2×2 混淆矩陣：**
   ```
   預測結果        | 有變化 | 無變化
   ---+---+---+---+--------+----------
   實際有變化      |   TP   |    FN
   實際無變化      |   FP   |    TN
   ```

2. **計算下列指標：**
   - **Overall Accuracy（OA，總體精度）：** $(TP + TN) / (TP + FP + TN + FN)$
   - **Producer's Accuracy（PA，製圖者精度）：** $TP / (TP + FN)$  
     實際有變化的像素中，我們成功偵測到多少？
   - **User's Accuracy（UA，使用者精度）：** $TP / (TP + FP)$  
     我們判定為有變化的像素中，有多少是真的？
   - **Kappa 係數：** $\kappa = \frac{OA - p_e}{1 - p_e}$，其中 $p_e$ 為隨機一致的期望值
   - **F1-score：** $2 \times \frac{\text{PA} \times \text{UA}}{\text{PA} + \text{UA}}$

3. **加分（+5%）：** 自行利用 Google Earth Pro 的時序高解析影像，在馬太鞍區域收集 20 個以上的真值點（ground truth points），比較颱風前後影像。每個點需記錄為 `lon, lat, ground_truth_class, source`，其中 `source` 可為 `"Google Earth Pro"` 或 `"news report"`。之後請用你自己的點重新跑一次精度評估，並與老師提供的 GeoJSON 結果比較。這才是實務上較完整的遙測驗證流程。

**繳交成果：**
- 混淆矩陣顯示（可用 sklearn 的 `confusion_matrix` 搭配 heatmap）
- 指標表：OA、PA、UA、Kappa、F1
- 解釋文字：`PA=X% means we detected X% of actual changes. UA=Y% means Y% of our predictions were correct.`
- （若做加分）`my_validation_points.geojson` 與老師資料 vs. 自建資料的比較表

---

### Task 4：信心地圖與三分區分類（15%）+「假性水體」錯誤案例

建立一份可支援實務決策的**信心分區圖**：

**必做：「假性水體（Phantom Water）」比較成果**

在製作信心分區之前，請先完成一組並排比較圖，說明雲遮罩的重要性：

1. **子圖 A：** 未套用雲遮罩的 ΔNDWI（原始差值）
2. **子圖 B：** 套用雲遮罩後的 ΔNDWI（使用 Task 1 的 SCL 交集遮罩）
3. **子圖 C：** 差異圖，凸顯未遮罩雲層造成的假陽性區域
4. **圖說：**  
   `Without cloud masking, clouds and shadows create artificial 'water' signals (phantom water). Applying SCL masks removes these artifacts and produces accurate inundation mapping.`

此成果的目的，是證明你理解資料品質問題，也理解為何驗證步驟不可省略。

---

1. **依偵測強度定義信心區域：**
   - **Zone 1（高信心）：** $|\Delta\text{NDVI}| > 1.5 \times \text{threshold}$，代表變化訊號強烈
   - **Zone 2（低信心）：** 介於 threshold 與 Zone 1 邊界之間，代表接近門檻的邊界變化
   - **Zone 3（無偵測）：** $|\Delta\text{NDVI}| \leq \text{threshold}$，代表無明顯變化

2. **計算面積統計：**
   - 高信心區：___ km²
   - 低信心區：___ km²
   - 無偵測區：___ km²
   - 全研究區面積：___ km²

3. **地圖視覺化：**
   - 三色地圖（例如紅色 = 高、黃色 = 低、藍色 = 無）疊加於底圖上
   - 附圖例、北箭頭與比例尺

**實作註記：** 若第 2 題最佳門檻值為負值，請在程式中明確統一比較邏輯。常見做法是改以 `abs(threshold)` 判定強度，或直接對帶符號的 ΔNDVI 使用一致的區分規則，避免 `|ΔNDVI|` 與負門檻相乘後導致判斷失真。

**繳交成果：**
- 三色信心分區圖
- 各區面積（km²）表格
- 說明句：`High confidence zones cover X km², representing the core impact area.`

---

### Task 5：經驗證的災害報告（15%）

請綜合 Task 1–4，撰寫一份專業評估報告：

**報告結構（Markdown，約 500–800 字）：**

1. **Executive Summary（執行摘要，約 100 字）**
   - 事件：馬太鞍堰塞湖形成
   - 主要發現：變化面積、信心水準
   - 建議：Safe / Caution / Danger 區域

2. **Change Detection Analysis（變異檢測分析）**
   - 引用 Task 1 的 ΔNDVI / ΔNDWI / ΔBSI 結果
   - 說明 Task 2 的最佳門檻值與理由
   - 納入 Task 3 的混淆矩陣與精度結果

3. **Confidence Assessment（信心評估）**
   - 說明 Task 4 的三個信心區與其面積
   - 哪些區域需要立即處置？

4. **Ground Truth Validation（地面真值驗證）**
   - 資料來源：老師提供的 CSV / GeoJSON 或你自行收集的資料
   - 樣本點數量與位置
   - 與光譜結果是否存在不一致情況？

5. **Recommendations（建議）**
   - 對撤離規劃者：`High confidence zones have XX% certainty of impact`
   - 對監測團隊：`Return in [time] to revalidate low-confidence zones`
   - 對災防管理者：`Current accuracy enables [operational decision]`

**繳交成果：** 在 notebook 中加入標題為 `## 5. ARIA v6.0 Report` 的 markdown 區塊

---

### Task 6：AI Advisor — LLM 評估（10%）

將你的精度指標餵給一個大型語言模型（LLM），請它提供作業層級的評估意見：

**步驟：**

1. 先整理一段核心指標摘要：
   ```
   - OA: X%
   - PA: Y%
   - UA: Z%
   - Kappa: K
   - High confidence area: A km²
   - Threshold: T
   ```

2. 使用 ChatGPT、Claude、Gemini 等任一 LLM，輸入以下提示：
   > "Given these accuracy metrics from remote sensing validation of a barrier lake disaster,
   > what confidence level would you assign to operational decisions?
   > What additional data would improve confidence?"

3. **記錄完整互動：**
   - 將你使用的 prompt 與 LLM 回覆完整貼進 notebook
   - 再補上你自己的解讀：`The LLM highlights... which aligns/conflicts with...`

**繳交成果：** 建立標題為 `## 6. AI Advisor Input` 的 markdown 區塊，內容包含 prompt、回覆與反思

---

### Task 7：與第 8 週 Eyewitness Impact Table 交叉比對（10%）

請找回你第 8 週的 Eyewitness Impact Table，並與本週成果比較：

**比較表格式：**

| 圖層 | W8 發現 | W9 驗證後發現 | 是否一致 | 備註 |
|------|---------|----------------|----------|------|
| 植生受損 | "Damaged" / "Intact" / "?" | 高 / 低 / 無信心變化 | Y/N | 例如：W9 證實 W8 的受損範圍 |
| 水體淹沒 | … | … | Y/N | … |
| 土石堆積 | … | … | Y/N | … |

**請回答下列問題：**
1. 驗證結果是支持還是否定了第 8 週的目視判釋？
2. 哪些區域的精度指標顯示較高不確定性？第 8 週是否高估或低估了這些區域？
3. 經過驗證後，你對災害影響範圍的信心是否改變？

**繳交成果：** 建立 markdown 區塊 `## 7. Week 8 vs. Week 9 Comparison`，附表格與 3–4 句分析

---

## 專業標準

### 1. 環境可重現性

**`.env` 檔（不要 commit 到 GitHub）：**
```
PRE_ITEM_ID=S2A_MSIL2A_...
MID_ITEM_ID=S2A_MSIL2A_...
POST_ITEM_ID=S2A_MSIL2A_...
BBOX_WEST=121.28
BBOX_SOUTH=23.56
BBOX_EAST=121.52
BBOX_NORTH=23.76
THRESHOLD_BEST=-0.15
```

**在 notebook 中：**
```python
import os
from dotenv import load_dotenv

load_dotenv()
PRE_ITEM_ID = os.getenv('PRE_ITEM_ID')
MID_ITEM_ID = os.getenv('MID_ITEM_ID')
POST_ITEM_ID = os.getenv('POST_ITEM_ID')
```

### 2. Captain's Log（Markdown 區塊）

在每個主要程式區段之間，請插入 markdown 區塊，說明：
- 你正在做什麼，以及為什麼這樣做
- 預期輸出是什麼
- 有沒有值得注意的觀察或意外發現

範例：
```markdown
## Captain's Log: Threshold Optimization

我們正在針對 ΔNDVI 掃描 -0.05 到 -0.25 的門檻值，
目的是找出 PA 與 UA 最平衡的位置。
F1-score 是主要評估指標。我預期 F1 會在
-0.15 左右達到高峰，因為第 8 週資料分布大致如此。
```

### 3. 程式碼文件化

- 每個函式都要有 docstring，至少說明 1 行摘要、參數與回傳值
- 註解要說明**為什麼**這樣做，而不只是**做了什麼**
- 變數名稱需具可讀性，不要使用 `x`、`df1`、`result` 這類模糊命名

---

## 評分標準（100%）

| 任務 | 項目 | 配分 | 標準 |
|------|------|------|------|
| **1. 變異檢測** | 光譜指數（NDVI、NDWI、BSI） | 12% | 三種指數皆正確計算；差值圖清楚 |
| | 視覺化 | 8% | 2×2 或 3×2 子圖；colorbar 標示完整；附統計表 |
| **2. 門檻值最佳化** | 掃描設計 | 10% | 至少 5 個門檻；範圍合理；有計算 F1 / PA / UA |
| | 圖表與表格 | 10% | 門檻值對指標的圖清楚；結果表整理完整 |
| **3. 混淆矩陣** | 2×2 矩陣 | 8% | TP / FP / TN / FN 正確；格式清楚 |
| | 精度指標 | 7% | OA、PA、UA、Kappa、F1 皆正確計算 |
| | 解釋能力 | 5% | 能結合作業情境說明每個指標的意義 |
| **4. 信心地圖** | 分區分類 | 8% | 三個分區定義清楚；面積正確計算 |
| | 視覺化 | 7% | 色彩分區圖、圖例與整體專業度佳 |
| **5. 災害報告** | 內容與結構 | 9% | 執行摘要、分析、建議皆清楚完整 |
| | 文字品質 | 6% | 精簡、專業，無明顯文法或拼字錯誤 |
| **6. AI Advisor** | Prompt 與回覆 | 5% | Prompt 有思考；回覆完整記錄；有個人反思 |
| **7. W8 vs. W9 比較** | 比較正確性 | 4% | 表格能正確對照兩週結果 |
| | 分析 | 6% | 能解釋一致 / 不一致原因，並提出證據 |
| **專業標準** | `.env` 可重現性 | 3% | Item ID 存於 `.env`；程式能從環境讀取 |
| | Captain's Log | 2% | 至少 3 個 markdown 區塊說明推理過程 |
| | 程式品質 | 2% | 註解適當、函式有文件、命名清楚 |

**總分：100%**

---

## 中英詞彙對照

### 英文術語
- Change Detection = 變異檢測
- Producer's Accuracy = 製圖者精度（或測繪精度）
- User's Accuracy = 使用者精度
- Overall Accuracy = 總體精度
- Confidence Map = 信心地圖
- Threshold = 門檻值 / 閾值
- Ground Truth = 地面真值 / 地理事實

### 中文概念
- **漏報率（Omission Error）** = 1 − PA（實際有變化但未檢出）
- **虛警率（Commission Error）** = 1 − UA（預測有變化但實際無）
- **Kappa 係數** = 考慮隨機一致性的精度指標
- **信心分區** = 高、低、無偵測三個區域

---

## 重要提醒：學術責任與成果驗證

> **⚠️ 警告：你必須對自己的作業內容負責。**

前幾週有些同學直接繳交原始輸出，卻沒有檢查結果是否正確，甚至沒有確認結果是否合理。這在遙測工作中是**非常危險**的：未經驗證的地圖可能導致錯誤撤離決策、資源錯置，甚至漏判風險。

**在繳交之前，你必須做到：**

1. **檢查每一個數值是否合理。** 如果你的 OA = 99.9% 或 Kappa = 0.00，就應該立刻警覺並自問：這在物理上合理嗎？
2. **檢查每一張圖。** 差值圖是否在你預期的區域（例如湖區）顯示變化？還是訊號四散、毫無空間邏輯（通常代表程式錯誤或未遮罩的雲）？
3. **理解你寫下的內容。** 若有人問你「為什麼選這個門檻值？」，你能不能清楚回答？若不能，代表作業還沒完成。
4. **不要盲目複製貼上。** 無論是 demo notebook、同學程式碼，或是 AI 工具輸出，只要你不理解，就無法驗證結果。

**不懂可以提問（NTUCool、office hours、課堂上都可以），但不要敷衍交差。**  
**You are always welcome to ask questions, but do not submit work you haven't verified.**

若你繳交的是未驗證的輸出，即使程式可以順利執行，也會被扣分。因為「跑得動但結果錯誤」的 notebook，比直接報錯更危險，因為它看起來像是對的，卻可能誤導決策者。

---

## 繳交檢查清單

- [ ] **所有輸出都已驗證**：每個指標、圖表與表格都檢查過合理性
- [ ] Jupyter notebook 命名為 `Week9_ARIA_v60_[Your_Name].ipynb`
- [ ] `.env` 檔存在（可放真實或示意 item ID，但不得公開分享）
- [ ] 7 個任務皆完成且具備對應成果
- [ ] 呈現專業：markdown 清楚、圖表完整、表格整齊
- [ ] notebook 中穿插 Captain's Log 區塊
- [ ] 最後一節有完成第 8 週比較
- [ ] 程式可重現（助教可順利執行）
- [ ] 於截止日前（23:59 前）上傳至 NTUCool

---

## 建議完成版繳交架構

若你要讓 notebook 與報告最容易對照評分標準，建議採用以下完整架構：

1. `# ARIA v6.0: Matai'an Barrier Lake Disaster Audit`
   - 作業標題、姓名、學號、日期

2. `## Captain's Log: Environment and Reproducibility`
   - 載入 `.env`
   - 定義 `PRE_ITEM_ID`、`MID_ITEM_ID`、`POST_ITEM_ID`
   - 定義 `MATAIAN_BBOX` 與 `LAKE_BBOX_LONLAT`
   - 說明資料來源與可重現性

3. `## 1. Quantitative Change Detection`
   - 讀取 Sentinel-2 波段與 `SCL`
   - 建立 `valid_pre`、`valid_mid`、`valid_post`、`valid`
   - 計算 `ndvi_*`、`ndwi_*`、`bsi_*`
   - 計算 `ΔNDVI`、`ΔNDWI`、`ΔBSI`
   - 繪製差值圖與統計表

4. `## Captain's Log: Threshold Optimization`
   - 說明為何掃描門檻值、預期觀察到什麼

5. `## 2. Threshold Optimization`
   - 設定至少 5 個 threshold
   - 用 `validation_points.geojson` 計算 TP / FP / TN / FN
   - 產出 F1 / PA / UA 圖與表
   - 選出最佳門檻值並解釋原因

6. `## Captain's Log: Accuracy Assessment`
   - 說明為何需要混淆矩陣與精度指標

7. `## 3. Confusion Matrix and Accuracy Assessment`
   - 顯示 2×2 混淆矩陣
   - 列出 OA、PA、UA、Kappa、F1
   - 解釋各指標在本案例中的意義
   - 若有加分，放入自建驗證點比較

8. `## Captain's Log: Phantom Water and Confidence Zones`
   - 說明雲遮罩前後比較與三分區目的

9. `## 4. Confidence Map and Three-Zone Classification`
   - Phantom Water 三圖比較
   - 三分區分類規則
   - 面積統計表
   - 最終信心分區圖（圖例、比例尺、北箭頭）

10. `## 5. ARIA v6.0 Report`
   - `### Executive Summary`
   - `### Change Detection Analysis`
   - `### Confidence Assessment`
   - `### Ground Truth Validation`
   - `### Recommendations`

11. `## 6. AI Advisor Input`
   - Prompt
   - LLM 回覆
   - 個人反思

12. `## 7. Week 8 vs. Week 9 Comparison`
   - 比較表
   - 3–4 句分析

13. `## Appendix`（建議）
   - 參考資料
   - 額外圖表
   - `my_validation_points.geojson` 說明（若有）

**判定原則：** 只要你的 notebook 能清楚對應到上述 1–12 項，且每一節都有「程式 / 圖 / 表 / 解釋文字」四種核心元素，基本上就符合作業要求的完整架構。

---

## 其他資源

- **scikit-learn metrics：** https://scikit-learn.org/stable/modules/model_evaluation.html
- **NDVI 解讀：** https://www.usgs.gov/faqs/what-ndvi-normalized-difference-vegetation-index
- **混淆矩陣教學：** https://en.wikipedia.org/wiki/Confusion_matrix
- **蘇老師第 8 週 notebook：** 請至 NTUCool 下載

---

## 聯絡與支援

- **有問題？** 請在 NTUCool Discussion 發問，或參加 office hours
- **資料異常？** 請確認你的 Sentinel-2 項目來自 2019–2020（馬太鞍事件相關日期）
- **環境錯誤？** 請確認第 9 週 Pre-Lab 所需 conda / pip 套件是否完整

**祝順利，並記住：驗證，是讓地圖從「看起來很酷」走向「值得信任的科學」之間的橋梁。**

---

*第 9 週作業說明完*
