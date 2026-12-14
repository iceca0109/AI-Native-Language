# AI 原生計算語言（AI-Native Computational Language · `S-CTCA`）

[English](README.md) | **繁體中文 (Traditional Chinese)**

> **核心科學問題**  
> **資訊應該以什麼樣的數學形式存在，才能讓神經網路更有效率地學習、思考、儲存知識及進行計算？**

本專案是一項關於 **AI 原生計算語言** 的理論與實證研究——它不是供人類閱讀的文字語法，也不是外掛在神經網路旁的符號求解器，而是一種內生的數學表示與計算代數：讓**資料、共享未知關係、條件規則（Rule-as-Data）與可逆／不可逆狀態更新**原生共存於多項式維度的實數矩陣空間中，同時保持端到端可微與長鏈穩定性。

---

## 核心思想與架構

### 1. 單一代數路線的結構瓶頸
- **$\mathbb{F}_2$／模二代數表示**：面臨指數級實線性表示維度（$2^n - 1$）與對蹠相位抵消（Walsh 譜皆為 $\pm 2^{-m}$），在僅給端點監督時形成毫無梯度的統計查詢（SQ）沙漠。
- **純等距正交群 $O(d)$ ＋ 零維點吸引子**：$O(d)$ 中唯一滿足冪等律 $e^2 = e$ 的元素是恆等算子 $I_d$，無法原生嵌入非可逆認知操作（合取、遺忘、覆寫、演繹閉包）；而零維點吸引子在面對共享未知變數時必然強迫產生幻覺。
- **單視角不可能性**：連最簡單的條件更新規則 $B' = A \vee B$（即使允許引入任意多隱藏變數）皆同時違反 $\mathbb{F}_2$-仿射封閉、$\mathbb{R}$-仿射封閉與 Schaefer 三元多數決多態性（$\operatorname{Maj}$），證明單靠仿射／二次算子或單靠 2-SAT 熱帶矩陣在原理上都無法形成認知閉環。

### 2. 統一認知閉環架構：**`S-CTCA`**
我們提出 **分層蔡氏—熱帶認知代數 `S-CTCA`（Stratified Choi–Tropical Cognitive Algebra：`LF-COA / S-CREO ⊣ Sp-HTMA`）**，無需外部神經控制器硬切即可達成原生資訊互操作與認知閉環 $K_{t+1} = \operatorname{Reason}(K_t, R_t)$：

| 核心模組 | 數學物件 | 承擔之認知功能 | 關鍵數學與學習優勢 |
|---|---|---|---|
| **`LF-COA`** | 局部因子化蔡氏半正定算子（`LPDO`） | 離散共享未知糾纏、條件變換與 **Rule-as-Data** | 狀態與規則同屬半正定算子，普適縮併 $\operatorname{Eval}(J(\mathcal{R}), \rho)$ 自動加總分支並一步退糾纏（Schmidt 秩 `2 -> 1`）；於 $\mathsf{CyclicLock}_q$ 達成固定 $d=2$ vs. 古典行隨機 $D \ge q$ 維度分離。 |
| **`S-CREO`** | 分層預解算子 $(w, P, W, \mu)$ ＋ 三穩態高原純化 $\Psi_\eta$ | 連續仿射／高斯約束、高樹寬等式環與軟不確定性保護 | 硬投影 $P^2=P$ 與軟精度 $W|_{\operatorname{Im}P}\succ 0$ 分離（免除 $\infty-\infty$ 奇異點）；非漸近 Davis–Kahan 證明 $\tilde{\Omega}(\sqrt{k})$ 倍單格去噪且零漂移保留真實軟不確定性。 |
| **`Sp-HTMA`** | 二分冪等體部稀疏熱帶代數（$\max^{\text{sp}}_\tau / \min^{\text{sp}}_\tau$） | 多步邏輯演繹與完整 **Horn-SAT（P-完備）**，突破 $\operatorname{Maj}$ 封頂 | 具 Danskin $C^1$ 精確保守梯度（零旋度）、行次隨機 Jacobian（$\|J^{(t)}\|_\infty \le 1$）、零誘餌梯度洩漏與圖規模無關結晶誤差界 $\le \frac{L\tau}{2}$。 |
| **齊次預解伴隨橋（$\alpha_\tau \dashv \gamma$）** | $\alpha_\tau(K)(\ell) = M \cdot \frac{\operatorname{tr}(\Pi_{\bar\ell}K)}{\operatorname{tr}(\Pi_{\bar\ell}K)+\tau\operatorname{tr}(K)+\tau^2}$ | 算子態與邏輯層之原生雙向互操作橋梁 | 全域 $C^\infty$ 無 $0/0$ 奇異點；中間步驟維持未歸一化 CP-TNI 狀態，無條件保持跡範數 1-Lipschitz 穩定直至矛盾 $\bot \equiv 0$。 |

### 3. 五條邏輯獨立的生成公理（`I1–I5`）
1. **I1 — 有序雙埠非可逆認知閉合**：狀態、共享未知關係與規則同構，對結合律合成、冪等合取與遺忘封閉。
2. **I2 — 多項式實算子實現與規範等變**。
3. **I3 — 變秩／三穩態軟保護吸引子與 1-Lipschitz 穩定**。
4. **I4 — 非對蹠保守次隨機梯度幾何**（低躍遷可學習性）。
5. **I5 — 超圖局部因子化與 $O(q^2)$ 局部寫入**（嚴格證明邏輯獨立於 `I1–I4`）。

---

## 主要實證結果摘要

全數 7 支實驗皆附可重跑腳本、固定隨機種子與原始 JSON 數據（見 `experiments/`）：

- **嚴格同等 1-bit 端點監督學習分離（`exp1_endpoint_learnability.py`，NumPy CPU）**：  
  相同 2 層 MLP（`13,569` 參數）、零中間標籤（$n=40, m=8$）下，$\mathbb{F}_2$ 二次複合測試集崩於隨機猜測（`0.5130 ± 0.0107`），而單調閾值錐與平衡熱帶蘊涵鏈分別達 **`0.9982 ± 0.0009`** 與 **`0.9982 ± 0.0004`**（10% 標籤雜訊下仍達 `0.8487 / 0.8493`）。
- **原生認知閉環與未見規則組合零樣本泛化（`exp7_sctca_closed_loop.py`，PyTorch CUDA，5 seeds）**：  
  在「共享未知糾纏 $\to$ Rule-as-Data 條件算子變換（零誤差保護軟知識 $D$） $\to$ 經 $\alpha_\tau$ 觸發跨 $\operatorname{Maj}$ Horn 規則 $\to$ 回寫參與下步推理」三步閉環任務上，僅 **`293` 參數**的 **`S-CTCA`** 達成 **`OOD_Acc = 0.7763`**、**`SoftD_MAE = 0.00000`**，全面領先：
  - 外部控制器拼接 `External_Glued_MLP`（`0.5959`，**+18.0%**）
  - `DeltaProduct`（`0.6551`，**+12.1%**）與行隨機矩陣 `ColStoch`（`0.7125`，**+6.4%**）
  - 17 倍參數 `Transformer`（`0.4047`，**+37.2%**）與 `VSA/HRR`（`0.3699`，**+40.6%**）
- **嚴格同語義多步 Horn+3-OR 推理（`exp5_sp_htma_and_semantic_parity.py`，PyTorch CUDA）**：  
  在完全相同輸入輸出語義與 1-bit 端點監督下，**`Sp-HTMA`（4,160 參數）** 達 **`0.9943`** 測試／**`0.9910`** OOD 準確率，勝過 3 倍參數 Transformer（`0.9897`）、VSA/HRR（`0.9895`）、Probabilistic Circuits（`0.9871`，小樣本 OOD 領先 **`+18.3%`**）與 MLP（`0.9726`）；在 10% 含噪稠密壓力測試（$n=24$）下以 **`0.9928`** 遠勝 `ST-Softmin`（`0.8569`）與 `Log-Mean-Exp`（`0.7910`）。
- **非對角相干性雙面實證（`exp4_offdiag_separation.py`）與軟不確定度保護（`exp6_screo_psi_denoising.py`）**：  
  - 純離散固定基底 $T_{10}$（$L=1024$）：行隨機矩陣（`1.0000`）追平 `HOC`（`1.0000`），確認純離散 $T_d$ 不需非對角項。
  - $\mathsf{CyclicLock}_5$（$L=1024$）：`HOC_d2`（28 參數）達正向零誤報邊界 `+0.1023`，抹除非對角消融立即崩潰至 `0.00`，`ColStoch_D2` 失敗（`-0.0160`）。*（誠實限制：大素數 $q=11, 23$ 與連續 $SO(2)$ 在單階段隨機初始化 BPTT 下遭遇高頻三角局部極小值。）*
  - `S-CREO + Psi_eta` 在全區間 $\kappa_* \in \{0.05, 0.20, 0.35, 0.70\}$ 將軟誤差壓至 `0.033–0.063`（對比原版 McWeeny `0.9925` 全滅），實證恆定 **`0.70√k`** 單格去噪增益（$k=256$ 達 `11.18×`）。
- **八項嚴格紀錄與修補之反例（[docs/counterexamples-and-insights.md](docs/counterexamples-and-insights.md)）**：  
  涵蓋未截斷軟 Floyd–Warshall 在 $k$-團上因自交二元樹路徑產生的 $-\Theta(2^k\tau)$ 爆炸、`ST-Softmin` FW 反向梯度精確爆炸為 $(3/2)^k - 5/4$（與 PyTorch autograd 誤差 `0.00e+00`）、`Log-Mean-Exp` 之 $+\tau\ln(R+1)$ 假懷疑漂移，以及多步耦合雙尺度結晶條件 $\tau_{\text{sp}} \ll \tau_\alpha$。

---

## 目錄結構

```text
AI-Native-Language/
├── README.md                                        # 英文總覽
├── README.zh-TW.md                                  # 繁體中文總覽（本檔案）
├── docs/
│   ├── architecture-and-results-zh.md               # 完整技術架構、定理與實驗報告（繁體中文）
│   └── counterexamples-and-insights.md              # 八項關鍵數學反例與設計原則彙整
└── experiments/
    ├── exp1_endpoint_learnability.py                # 同等 1-bit 端點監督學習分離（NumPy）
    ├── exp2_tropical_drift_and_crystallization.py   # 軟熱帶漂移階層與 2-SAT 結晶（NumPy）
    ├── exp3_irreversible_operators.py               # CREO_bot 結合律、McWeeny 去噪與 HOC L=1024（NumPy）
    ├── exp4_offdiag_separation.py                   # 純 T_10 vs CyclicLock_q 非對角分離（PyTorch）
    ├── exp5_sp_htma_and_semantic_parity.py          # Sp-HTMA vs ST-Softmin/LME 與同語義強基線（PyTorch）
    ├── exp6_screo_psi_denoising.py                  # 分層 S-CREO + Psi_eta vs McWeeny/VSA 與公理 I5（PyTorch）
    ├── exp7_sctca_closed_loop.py                    # 端到端 S-CTCA 認知閉環與未見組合泛化（PyTorch）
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
```

## 開放問題與後續方向
1. **攻克高頻旋轉 BPTT 優化瓶頸**：以頻率課程、譜初始化或對數李代數參數化突破大素數 $\mathsf{CyclicLock}_q$（$q=11, 23$）與 $SO(2)$ 之局部極小值。
2. **結構化低秩 Rule-as-Data 與自動雙尺度退火**：為 `LF-COA` 規則算子引入規範固定，將未見組合泛化自 `0.7763` 推向 `>0.95`。
3. **真實神經符號基準測試**：在 **CLUTRR**、**ProofWriter** 與含噪多跳知識圖譜上進行同預算正面對決。
