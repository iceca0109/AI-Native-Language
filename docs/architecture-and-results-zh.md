# AI 原生計算語言與雙向類大腦神經架構技術報告（`S-CTCA` & `B-FECA-TRW`）

## 摘要

本研究探索一個根本科學問題：**資訊應該以什麼樣的數學形式存在——以及此數學結構能解鎖何種雙向神經網路架構——才能讓神經網路更有效率地學習、思考、儲存知識及進行計算？**

我們首先釐清既有單一代數與單向神經網路的三大結構牆：(1) $\mathbb{F}_2$ 模二表示會引發指數實維度爆炸（$2^n-1$）與對蹠相位抵消（$\pm 2^{-m}$ Walsh 譜），在端點監督下形成 SQ 沙漠；(2) 純等距群 $O(d)$ 中唯一冪等元僅為 $I_d$，無法原生嵌入合取、遺忘與覆寫，且零維點吸引子會強迫未知變數產生幻覺；(3) 連最簡條件更新 $B' = A \vee B$ 也同時違反仿射封閉與 Schaefer 多數決（$\operatorname{Maj}$），而傳統單向網路無法在不重訓下同時完成前向演繹、逆向反證、競爭溯因與自上而下感知修復。

為此，我們提出以統一算子—熱帶基底 **`S-CTCA`（`LF-COA / S-CREO ⊣ Sp-HTMA`）** 支撐的雙向類大腦架構 **`B-FECA-TRW ⊕ Convex-HARM ⊕ PH-MON`**，完整落實「編碼器 $\to$ AI 原生語言 $\updownarrow$ 雙向新型神經網路 $\leftrightarrow$ 內生數學推理 $\updownarrow$ 主動知識記憶 $\to$ POVM 觀察解碼器」的認知閉環。

---

## 一、五大獨立生成公理（`I1–I5`）

1. **I1 有序雙埠非可逆認知閉合**：狀態、共享未知關係與運算規則同構，對結合律合成 $\circ$、冪等合取 $\wedge$ 與存在量化遺忘 $\exists_Y$ 封閉。
2. **I2 多項式實算子實現與規範等變**：於 $\operatorname{poly}(n)$ 維實矩陣／半環原生執行，對變數改名與局部規範群共軛等變。
3. **I3 變秩／三穩態軟保護吸引子與 1-Lipschitz 穩定**：透過保跡收縮通道與三穩態高原譜純化 $\Psi_\eta$ 穩定長鏈，不強迫未知自由度幻覺，也不破壞真實軟不確定性。
4. **I4 非對蹠保守次隨機梯度幾何**：複合原語維持單調錐投影或行次隨機保守梯度，從結構上排除模二對蹠相位抵消。
5. **I5 超圖局部因子化與 $O(q^2)$ 局部寫入**：局部約束更新僅改動相關超邊，複雜度與全域變數總數 $n$ 無關（嚴格證明邏輯獨立於 `I1–I4`）。

---

## 二、核心數學構造

### 2.1 `S-CTCA` 算子—熱帶統一基底
- **`LF-COA` 與 `HOC` 雙 Kraus 通道**：透過 Choi–Jamiołkowski 同構將共享未知糾纏與條件規則（Rule-as-Data）統一為局部半正定算子，普適縮併 $\operatorname{Eval}(J(\mathcal{R}), \rho)$ 一步完成前向演進與退糾纏，並支援單步海森堡伴隨拉回。原子通道 $K_0 = I_d - \beta kk^\top,\; K_1 = \sqrt{\alpha\beta(2-\beta)}vk^\top$ 以單一平滑參數族於 $\le d$ 步生成 $O(d)$、$\le 2d-2$ 步生成 $T_d$ 且保跡 1-Lipschitz；於 $\mathsf{CyclicLock}_q$ 達成固定 $d=2$ vs. 古典行隨機 $D \ge q$ 維度分離。
- **`S-CREO` 與三穩態高原純化 $\Psi_\eta$**：剝離硬投影 $P^2=P$ 與軟精度 $0 \preceq W \preceq P$，引入吸收矛盾元 $\bot$ 恢復全域結合律；$\Psi_\eta$ 逐點不動保留 $[2\eta, 1-2\eta]$ 軟知識並一步歸零 $k-1$ 個 Wigner 噪音模態，非漸近 Davis–Kahan 球面去局域化證明 $\tilde{\Omega}(\sqrt{k})$ 倍單格去噪增益（對照 BBP 下界 $\kappa_* \le \sigma\sqrt{k}$）。
- **`Sp-HTMA` 與齊次預解伴隨橋**：以二分冪等稀疏熱帶聚合（$\max^{\text{sp}}_\tau / \min^{\text{sp}}_\tau$）覆蓋完整 Horn-SAT（P-完備），具 Danskin $C^1$ 保守次隨機梯度與圖規模無關 $\frac{L\tau}{2}$ 結晶界；經全域 $C^\infty$ 齊次預解橋 $\alpha_\tau(K)(\ell) = M \cdot \frac{\operatorname{tr}(\Pi_{\bar\ell}K)}{\operatorname{tr}(\Pi_{\bar\ell}K)+\tau\operatorname{tr}(K)+\tau^2}$ 保持未歸一化 CP-TNI 穩定（滿足 $\tau_{\text{sp}} \ll \tau_\alpha$ 零誤差結晶律）。

### 2.2 `B-FECA-TRW`：雙向凸自由能核心與 POVM 非破壞性觀察
- 將有向規則升維為超圖局部算子團上的對稱禁止態勢能 $H_c = \lambda_c |110\rangle\langle 110|$ 與對稱 Clark / Noisy-OR 溯因完成勢，結合 **Lieb 量子—古典 `Q-TRW` 嚴格凸自由能**（生成樹多面體邊權 $\rho_c \in (0, 1]$），消除星型樞紐熵稀釋並保證任意含環超圖上唯一不動點收斂。
- **$O(k)$ 無減法秩-1 對數空腔閉式**（配零自我反噬縮放空腔 $\theta^{\text{cav}} = \theta_{\text{node}} - \rho_c m_{c\to i}$）徹底消除 $2^{k+1}$ 展開；對數哈密頓 **Gibbs-Choi 融合** 零 `NaN` 且嚴格滿足結合律；輸出採局部 **POVM/Lüders 觀察解碼器**，較傳統坍縮解碼器具 $\ge \log_2 d$ bit 互資訊守恆優勢。

### 2.3 `Convex-HARM` 主動記憶、`O-EP` 免 BPTT 學習與 `PH-MON / TR-AME`
- **`Convex-HARM`**：高維鍵 Sparsemax 雙向共振搭配雙邊間隙條件（干擾項 $r_m \le \theta_{\text{thr}} - \lambda_m \Rightarrow a_m^*\equiv 0$、活躍項 $r_m \ge \theta_{\text{thr}} + \tau_{\text{mem}} \Rightarrow a_m^*\equiv 1$），具指數鍵容量 $S = \exp(\Omega(d_k\delta^2))$、千條精確零干擾、測試時 I5 零遺忘局部寫回與蔡氏多跳規則編譯。
- **非交換算子平衡傳播（`O-EP`）**：鎖定 $\beta \le 0.1\tau$ 時誤差 $O((\beta/\tau)^2)$，僅需自由態與弱推態局部對比即可取代 BPTT，達成 **$O(1)$ 深度顯存**。
- **`PH-MON` 與 `TR-AME`**：$M = R - J$（$R\succeq\mu I, J=-J^\top$）之隱式 Cayley 預解達成無條件收縮（$O(\kappa^2)\to O(\kappa)$），時間反演伴隨 $J\mapsto -J$ 於 $O(1)$ 顯存精確計算非對稱梯度；搭配倍增多尺度雙向中點對齊（`MultiScale-Bi`）與規範固定伴隨循環一致，徹底破除長窗高頻局部極小值與規則規範自由度。

---

## 三、全部 11 支可重跑實驗驗證總表（`experiments/exp1`–`exp11`）

| 實驗 | 核心任務與公平控制 | 關鍵定量結果 |
|---|---|---|
| **Exp-1** (`exp1_endpoint_learnability.py`) | 同等 1-bit 端點監督（零中間標籤、相同 2 層 MLP `13,569` 參） | `F2_Quad8` `0.5130` vs. 單調錐／平衡熱帶 **`0.9982 / 0.9982`**（10% 雜訊仍達 `0.8487 / 0.8493`） |
| **Exp-2** (`exp2_tropical_drift_and_crystallization.py`) | 軟動態規劃漂移重現、500 組隨機 2-SAT 與多步結晶 | 軟 FW 團爆炸精確吻合 `-59.097`；雙向環 2-SAT **`100.00%`**；未見多步結晶 **`1.0000`**（MLP `0.6423`） |
| **Exp-3** (`exp3_irreversible_operators.py`) | 預解結合律、McWeeny 去噪與 $T_6$ $L=1024$ 外推 | 結合律 **`100.0%`**；2% 微擾 $L=1024$：`HOC` **`1.000`**（誤差 `0.098`）vs. 無約束 RNN `0.513`（誤差 `150,524`） |
| **Exp-4** (`exp4_offdiag_separation.py`) | 純 $T_{10}$ vs. $\mathsf{CyclicLock}_q$ 非對角分離 | $T_{10}$ 上 `ColStoch` (`1.000`) 追平 `HOC`；$q=5$ 上 `HOC_d2` `+0.1023`（抹除非對角崩至 `0.00`、`ColStoch_D2` `-0.0160`） |
| **Exp-5** (`exp5_sp_htma_and_semantic_parity.py`) | 嚴格同語義 Horn+3-OR 與 10% 含噪稠密壓力（$n=24$） | 壓力測試 `Sp-HTMA` **`0.9928`**（勝 `ST-Softmin` `0.8569`、`LME` `0.7910`）；同語義 `Sp-HTMA`（`4,160` 參，`0.9943` / OOD `0.9910`）勝 3 倍參 Transformer、VSA、ProbCircuit（小樣本 OOD **`+18.3%`**） |
| **Exp-6** (`exp6_screo_psi_denoising.py`) | 雙層 `S-CREO + Psi_eta` 軟保護、BBP 與公理 I5 | 全區間軟誤差 **`0.033–0.063`**（原 McWeeny `0.9925` 全滅），恆定 **`0.70√k`** 增益（$k=256 \to 11.18\times$）；局部寫入 `4` vs. 稠密 `4,089` 元素 |
| **Exp-7** (`exp7_sctca_closed_loop.py`) | 3 步閉環與 6 組未見規則組合零樣本泛化（5 seeds） | `293` 參 `S-CTCA` 達 `OOD_Acc = 0.7763`、`SoftD_MAE = 0.00000`，勝外部拼接 `+18.0%`、DeltaProduct `+12.1%`、17 倍參 Transformer `+37.2%` |
| **Exp-8** (`exp8_tridirectional_and_depth_extrap.py`) | 純前向訓練零重訓三向推理與 $D=3\to 10$ 深度外推 | **`38` 參 `B-FECA-TRW`**：`Fwd=0.9978`、反證 **`0.8750` ($\Delta P=+0.745$)**、`Occam=1.00`；$D=3\to 10$ 雙向外推全 **`1.0000`**（單向基線與震盪 `DEQ-GNN` 崩至 `0.48–0.51`） |
| **Exp-9** (`exp9_topdown_perception_and_povm.py`) | 高噪感知修復（$\sigma=1.8$）、海森堡拉回與千輪 POVM | 雙向修復 **`+12.31%`**（`0.6477 -> 0.7708`；45 倍參 Transformer `0.8074`）；海森堡逆推恢復 **`1.0000 bit`**；千輪 POVM 守恆 **`1.0000 bits`**（坍縮解碼器 `0.4920`） |
| **Exp-10** (`exp10_convex_harm_memory_and_i5.py`) | 千條干擾 `Convex-HARM` 記憶場、I5 寫回與蔡氏編譯 | $S=50/200/1000$ 達 **`1.0000 / 1.0000 / 0.9056`**（`99.90%` 精確歸零，勝 `Softmax-Hopfield` `0.4917`、`RAG` `0.4972`）；I5 寫回 **遺忘 `0.0000` / `1.66 ms`**；蔡氏 4 跳編譯加速 **`4.21×`** |
| **Exp-11** (`exp11_nobptt_learning_and_phmon.py`) | 免 BPTT 顯存對決（$T=100$）、`PH-MON` 與雙瓶頸破冰 | `O-EP` 恆定 **`113.1 MB`**（較 `BPTT` `7,467.8 MB` **省 `66.0×` 顯存、快 `19.4×`**，`cos=1.000000`）；`MultiScale-Bi` 於 $\mathsf{CyclicLock}_{q=11,23}$ 雙雙 **`10/10`**；**`69` 參規範固定 `S-CTCA`** OOD 達 **`0.9461`**（`SoftD_MAE=0.00000`） |

---

## 四、誠實限制與開放方向

1. **純前向訓練下深層溯因落差**：純前向訓練時 3 跳溯因確信率（`0.3333`）與高噪感知（`0.7708` vs. 45 倍參 Transformer `0.8074`）尚低於雙向聯合訓練天花板，需於訓練期聯合啟用 Clark 完成勢。
2. **淺層延遲與極低溫精度**：淺層固定深度上 Python 迭代鬆弛較單步矩陣前向慢，待以融合 Triton/CUDA 核心優化；`Phantom-IFT` 受稀疏深度界 $K > D$ 限制。
3. **複雜度與真實基準**：奇 XOR 沮喪環仍具 Sherali–Adams 整性間隙，後續將以自適應團合併縮小間隙並於 **CLUTRR / ProofWriter / 萬條動態知識圖譜**展開端到端基準對決。
