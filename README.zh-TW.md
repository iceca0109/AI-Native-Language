# AI 原生計算語言與雙向類大腦神經架構（`S-CTCA` & `B-FECA-TRW`）

[English](README.md) | **繁體中文 (Traditional Chinese)**

> **核心科學問題**  
> **資訊應該以什麼樣的數學形式存在——又會解鎖什麼樣的雙向神經網路架構——才能讓 AI 更有效率地學習、思考、儲存知識及進行計算？**

本專案結合 **AI 原生計算語言** 與 **雙向類大腦神經架構改革**，探索以下閉環系統：

```text
外部世界的資訊
       ↓
    編碼器
       ↓
  AI 原生語言（S-CTCA / Gibbs-Choi / Sparsemax-Tropical）
       ↕
 雙向新型神經網路（B-FECA-TRW） ←→ 內生數學推理系統（PH-MON）
       ↕
  主動知識記憶場（Convex-HARM）
       ↓
  觀察／量測解碼器（POVM / Lüders）
       ↓
    外部輸出
```

不同於傳統單向神經網路（MLP、Transformer、RNN、SSM），資料、共享未知關係、條件規則（**Rule-as-Data**）與長期記憶皆原生共存於多項式維度實數矩陣空間中，透過**雙向凸自由能鬆弛、海森堡伴隨拉回與非破壞性觀察**完成思考與學習。

---

## 核心架構

### 1. 雙向凸自由能核心（`B-FECA-TRW`）與非破壞性觀察讀出
- **破解「邏輯不對稱 vs. 能量對稱」悖論**：將有向 Horn 規則（$A \wedge B \Rightarrow C$）升維為局部超圖算子團上的**對稱半正定禁止態哈密頓量**（$H_c = \lambda_c |110\rangle\langle 110|$），搭配對稱 Clark / Noisy-OR 溯因完成勢與微弱奧卡姆先驗，統一於全域嚴格凸的 **Lieb 量子—古典樹重加權（`Q-TRW`）自由能**（消除星型樞紐熵稀釋）。
- **$O(k)$ 無減法秩-1 對數空腔閉式**：完全避免 $2^{k+1}$ 團展開與浮點下溢，以同一套雙向平衡動力學原生統一**前向演繹**、**逆向反證（Modus Tollens）**、**競爭溯因**與**自上而下含噪感知修復**。
- **Gibbs-Choi 融合與 POVM/Lüders 觀察解碼器**：以蔡氏矩陣 $J(\mathcal{R})$ 同時支援前向薛丁格演進與單步海森堡糾纏拉回；輸出端採局部弱量測（`POVM`），讀取查詢結果時絕不坍縮或幻覺未觀測子系統的共享糾纏。

### 2. 主動雙向知識記憶場（`Convex-HARM`）
- 結合高維 **Sparsemax 語義鍵雙向共振路由**與盒式凸包勢能，滿足嚴格**雙邊鍵共振間隙條件**：干擾規則門控嚴格歸零（$a_m^* \equiv 0$，千條庫精確零干擾），活躍規則飽和維持（$a_m^* \equiv 1$）直至完全結晶。
- 支援**多跳漸進喚醒**、測試時滿足公理 **I5** 之 **$O(1)$ 零遺忘局部寫回**，以及將多跳算子鏈無損壓縮為單跳捷徑的**蔡氏連結積規則編譯**。

### 3. 免 BPTT 學習（`O-EP` / `Phantom-IFT`）與埠口哈密頓介面（`PH-MON` / `TR-AME`）
- **非交換算子平衡傳播（`O-EP`）**：僅需自由態與弱微擾態（$\beta \le 0.1\tau$，誤差 $O((\beta/\tau)^2)$）的局部對比即得精確真實梯度，實現 **$O(1)$ 深度顯存**，徹底消除 BPTT 的 $O(T)$ 顯存爆炸。
- **埠口哈密頓單調算子（`PH-MON`）與時間反演伴隨平衡（`TR-AME`）**：以 $M = R - J$（$R \succeq \mu I, J = -J^\top$）將有向連續流化為反對稱辛流，經隱式 Cayley 預解解除高頻剛性（$O(\kappa^2) \to O(\kappa)$）並以時間反演 $J \mapsto -J$ 於 $O(1)$ 顯存精確反傳非對稱梯度；搭配**倍增多尺度雙向中點對齊（`MultiScale-Bi`）**與**規範固定伴隨循環一致**，同時攻破高頻旋轉局部極小值與無結構規則規範模糊性。

### 4. 統一算子—熱帶基底（`S-CTCA`）與五大獨立生成公理（`I1–I5`）
- 基底由 `LF-COA`（離散蔡氏 `LPDO`）、`S-CREO + Psi_eta`（分層預解＋三穩態高原純化，非漸近 Davis–Kahan 證明 $\tilde{\Omega}(\sqrt{k})$ 單格去噪且零破壞軟不確定性）與 `Sp-HTMA`（P-完備 Horn-SAT、Danskin 保守次隨機梯度與圖規模無關 $\frac{L\tau}{2}$ 結晶界）構成，並以全域 $C^\infty$ 齊次預解伴隨橋 $\alpha_\tau \dashv \gamma$ 達成無奇異跨層閉環。
- **五大邏輯獨立公理**：**I1** 有序雙埠非可逆認知閉合、**I2** 多項式實算子實現與規範等變、**I3** 變秩／三穩態軟保護吸引子與 1-Lipschitz 穩定、**I4** 非對蹠保守次隨機梯度幾何、**I5** 超圖局部因子化與 $O(q^2)$ 局部寫入。

---

## 主要實證結果摘要（11 支可重跑基準實驗）

所有腳本（`experiments/exp1`–`exp11`）均附固定隨機種子與原始 JSON 日誌：

| 實驗腳本 | 任務與公平強基線 | 關鍵定量結果 |
|---|---|---|
| **`exp8_tridirectional_and_depth_extrap.py`** | 單一權重零重訓三向推理（**僅純前向訓練**）與零捷徑深度外推（$D=3 \to 10$） | **`38` 參數 `B-FECA-TRW`**：`Fwd=0.9978`、成對控制反證 **`0.8750`（$\Delta P=+0.745$）**（超越 689 倍參全方向 `Masked-Trans` `+0.695`；所有前向基線皆 `0.0000`）、`Occam=1.00`；**$D=3 \to 10$ 雙向外推全達 `1.0000`**（單向 `Sp-HTMA` `0.4909`、`Graph-Trans` `0.5117`、`DEQ-GNN` `0.4805`）。 |
| **`exp9_topdown_perception_and_povm.py`** | 高噪感知自上而下修復（$\sigma=1.8$）、海森堡糾纏拉回與千輪 POVM 觀察 | `B-FECA-TRW`（`915` 參）雙向修復感知 **`+12.31%`**（`0.6477 -> 0.7708`；45 倍參 Transformer `0.8074`）；單步海森堡逆推恢復 **`1.0000 bit`** 糾纏（Schmidt `1->2`）；千輪 POVM 守恆 **`1.0000 bits`** / 鎖定 **`1.0000`**（坍縮解碼器 `0.4920`）。 |
| **`exp10_convex_harm_memory_and_i5.py`** | $S=50, 200, 1000$ 干擾記憶多跳喚醒、測試時 I5 寫回與蔡氏編譯 | **`Convex-HARM`**：`1.0000 / 1.0000 / 0.9056`（**`99.90%` 干擾精確歸零**，勝 `Softmax-Hopfield` `0.4917`、`RAG` `0.4972`）；測試時寫回達 **遺忘 `0.0000` / 新規則 `1.0000`（`1.66 ms`）**（`Online SGD` 遺忘 `0.6700`）；蔡氏 4 跳編譯誤差 **`0.00e+00`**、加速 **`4.21×`**。 |
| **`exp11_nobptt_learning_and_phmon.py`** | 免 BPTT 顯存／速度對決（$T=100$）、剛性 `PH-MON/TR-AME`、$\mathsf{CyclicLock}_{q=11,23}$ 與規範固定 OOD | $T=100$ 下 `BPTT` 撐爆顯存至 **`7,467.8 MB`（`5,585 ms`）**，**`O-EP`** 恆定 **`113.1 MB`（省 `66.0×` 顯存、快 `19.4×`、`cos=1.000000`）**；`MultiScale-Bi` 於 $\mathsf{CyclicLock}_{q=11, 23}$ 雙雙 **`10/10` 破冰**；僅 **`69` 參規範固定 `S-CTCA`** 未見規則組合泛化達 **`0.9461`**（`SoftD_MAE=0.00000`）。 |
| **`exp5` & `exp7`** | 嚴格同語義多步 Horn+3-OR 與三步閉環零樣本泛化 | `Sp-HTMA`（`4,160` 參）達 **`0.9943`** / OOD **`0.9910`**（勝 3 倍參 Transformer、VSA、ProbCircuit 小樣本 OOD `+18.3%`）；閉環 `S-CTCA` 勝外部拼接 `+18.0%`、DeltaProduct `+12.1%`、17 倍參 Transformer `+37.2%`。 |
| **`exp1`–`exp4`, `exp6`** | 同等 1-bit 端點學習、軟熱帶漂移階層、非對角相干性與軟去噪 | 同等 1-bit 分離：`F2_Quad8` `0.5130` vs. 單調／熱帶 **`0.9982`**；$\mathsf{CyclicLock}_5$ `HOC_d2` `+0.1023` vs. 對角消融 `0.00`；`S-CREO + Psi_eta` 軟誤差 `0.033–0.063` 與恆定 **`0.70√k`** 增益（$k=256$ 達 `11.18×`）。 |

---

## 目錄結構

```text
AI-Native-Language/
├── README.md                                        # 英文總覽
├── README.zh-TW.md                                  # 繁體中文總覽（本檔案）
├── docs/
│   ├── architecture-and-results-zh.md               # 完整技術架構、定理與實驗報告（繁體中文）
│   └── counterexamples-and-insights.md              # 15 項關鍵數學反例（CE-1–CE-15）與設計律彙整
└── experiments/
    ├── exp1_endpoint_learnability.py                # 同等 1-bit 端點監督學習分離（NumPy）
    ├── exp2_tropical_drift_and_crystallization.py   # 軟熱帶漂移階層與 2-SAT 結晶（NumPy）
    ├── exp3_irreversible_operators.py               # 預解結合律、McWeeny 去噪與 HOC L=1024（NumPy）
    ├── exp4_offdiag_separation.py                   # 純 T_10 vs CyclicLock_q 非對角分離（PyTorch）
    ├── exp5_sp_htma_and_semantic_parity.py          # Sp-HTMA vs ST-Softmin/LME 與同語義強基線（PyTorch）
    ├── exp6_screo_psi_denoising.py                  # 分層 S-CREO + Psi_eta vs McWeeny/VSA 與公理 I5（PyTorch）
    ├── exp7_sctca_closed_loop.py                    # 端到端 S-CTCA 認知閉環與未見組合泛化（PyTorch）
    ├── exp8_tridirectional_and_depth_extrap.py      # 零重訓三向統一推理與 D=3->10 雙向外推（PyTorch）
    ├── exp9_topdown_perception_and_povm.py          # 高噪感知修復、海森堡拉回與千輪 POVM 觀察（PyTorch）
    ├── exp10_convex_harm_memory_and_i5.py           # 千條 Convex-HARM 記憶、I5 局部寫回與蔡氏編譯（PyTorch）
    ├── exp11_nobptt_learning_and_phmon.py           # O-EP/Phantom-IFT 免 BPTT、PH-MON 與 CyclicLock 10/10（PyTorch）
    └── exp*_results.json                            # 完整原始實驗 JSON 輸出
```

## 重跑實驗

```bash
# 純 CPU（僅需 NumPy）
python experiments/exp1_endpoint_learnability.py
python experiments/exp2_tropical_drift_and_crystallization.py
python experiments/exp3_irreversible_operators.py

# PyTorch（建議使用 GPU；亦支援 CPU）
python experiments/exp4_offdiag_separation.py
python experiments/exp5_sp_htma_and_semantic_parity.py
python experiments/exp6_screo_psi_denoising.py
python experiments/exp7_sctca_closed_loop.py
python experiments/exp8_tridirectional_and_depth_extrap.py
python experiments/exp9_topdown_perception_and_povm.py
python experiments/exp10_convex_harm_memory_and_i5.py
python experiments/exp11_nobptt_learning_and_phmon.py
```

## 開放問題
1. **訓練期雙向聯合 Clark 完成勢**：補齊純前向訓練下深層 3 跳溯因與極端高噪感知的最後差距。
2. **真實大型神經符號與動態知識圖譜基準**：在 **CLUTRR**、**ProofWriter** 與萬條動態知識庫上端到端驗證。
3. **自適應團合併與融合稀疏 Triton/CUDA 核心**：縮小奇 XOR 沮喪環之 Sherali–Adams 整性間隙並消除淺層迭代延遲。
