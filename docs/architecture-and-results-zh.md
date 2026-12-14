# AI 原生計算語言技術報告：分層蔡氏—熱帶認知代數（`S-CTCA`）

## 摘要

本研究探索一個根本科學問題：**資訊應該以什麼樣的數學形式存在，才能讓神經網路更有效率地學習、思考、儲存知識及進行計算？**

我們首先釐清既有單一代數路線的結構障礙：$\mathbb{F}_2$ 模二表示會引發指數級實線性維度爆炸（$2^n-1$）與對蹠相位抵消（$\pm 2^{-m}$ Walsh 譜），在端點監督下形成統計查詢（SQ）沙漠；純等距正交群 $O(d)$ 中唯一滿足冪等律 $e^2=e$ 的元素是 $I_d$，無法原生嵌入合取、遺忘與覆寫等非可逆認知操作；而即便是極簡條件更新 $B' = A \vee B$ 也同時違反仿射封閉與 Schaefer 三元多數決多態性（$\operatorname{Maj}$）。

為此，我們提出統一認知閉環語言 **`S-CTCA`（Stratified Choi–Tropical Cognitive Algebra：`LF-COA / S-CREO ⊣ Sp-HTMA`）**，結合局部蔡氏半正定算子（`LF-COA`）、分層凱萊—預解算子與三穩態高原純化（`S-CREO` × $\Psi_\eta$）、二分冪等體部稀疏熱帶代數（`Sp-HTMA`）以及全域 $C^\infty$ 無奇異齊次預解伴隨橋（$\alpha_\tau \dashv \gamma$），使共享未知關係、條件規則（Rule-as-Data）、可逆／不可逆變換與多步邏輯歸結能在多項式維度實數矩陣空間中原生互操作並閉合為 $K_{t+1} = \operatorname{Reason}(K_t, R_t)$。

---

## 一、五大獨立生成公理（`I1–I5`）

1. **I1 有序雙埠非可逆認知閉合**：狀態、共享未知關係與運算規則同構，對結合律合成 $\circ$、冪等合取 $\wedge$ 與存在量化遺忘 $\exists_Y$ 封閉。
2. **I2 多項式實算子實現與規範等變**：於 $\operatorname{poly}(n)$ 維實矩陣／半環原生執行，對變數改名與局部規範群共軛等變。
3. **I3 變秩／三穩態軟保護吸引子與 1-Lipschitz 穩定**：透過保跡收縮通道與三穩態譜純化穩定長鏈，不強迫未知自由度產生幻覺，也不破壞真實軟不確定性。
4. **I4 非對蹠保守次隨機梯度幾何**：複合原語維持單調錐投影或行次隨機保守梯度，從結構上排除模二對蹠相位抵消。
5. **I5 超圖局部因子化與 $O(q^2)$ 局部寫入**：局部約束更新僅改動相關超邊，複雜度與全域變數總數 $n$ 無關（嚴格證明獨立於 `I1–I4`）。

---

## 二、核心數學構造

### 2.1 `LF-COA`（局部蔡氏算子）與 `HOC` 雙 Kraus 原子通道
- 透過 Choi–Jamiołkowski 同構，將多變數共享未知糾纏態（如 $\rho_{AB} = \frac{1}{2}|00\rangle\langle 00| + \frac{1}{2}|11\rangle\langle 11|$）與條件運算規則（Choi 矩陣 $J(\mathcal{R})$，含不確定規則混合 $\rho_R = \sum_m p_m J(\mathcal{R}_m)$）統一為同類半正定局部算子因子。
- 規則作用與規則合成皆化為普適縮併 $\operatorname{Eval}(J(\mathcal{R}), \rho)$，無需外部控制器即自動加總條件分支並退糾纏（Schmidt 秩 `2 -> 1`）。
- 針對單暫存器動態追蹤，雙 Kraus 原子通道 $K_0 = I_d - \beta k k^\top,\; K_1 = \sqrt{\alpha\beta(2-\beta)} v k^\top$（$\beta\in[0,2], \alpha\in[0,1]$）以單一平滑參數族於 $\le d$ 步生成 $O(d)$、$\le 2d-2$ 步生成全有限轉換幺半群 $T_d$，無條件滿足跡範數 1-Lipschitz 穩定性。

### 2.2 `S-CREO`（分層凱萊—預解算子）與三穩態高原純化 $\Psi_\eta$
- 針對連續仿射／高斯觀測與任意高樹寬稠密等式環，將資訊狀態剝離為 $(w, P, W, \mu)$：硬投影 $P^2=P$ 鎖定硬約束，軟精度 $0 \preceq W \preceq P$（$W|_{\operatorname{Im}P}\succ 0$）承載真實軟不確定性，合取時的 Mahalanobis 殘差 $\Delta w \ge 0$ 直接成為熱帶懷疑度。引入吸收矛盾元 $\bot$ 後，預解合取 $\boxdot$ 與擴充凸二次位勢半群雙射同構，全域滿足交換律與結合律，且 Woodbury-Schur 遺忘在奇異邊界無除法爆炸。
- 提出 $C^1$ **三穩態高原譜純化 $\Psi_\eta$**：逐點不動保留 $[2\eta, 1-2\eta]$ 內的真實軟知識特徵值、一步歸零 $k-1$ 個 Wigner 噪音模態。以自包含 Davis–Kahan 與 GOE 正交穩定子群球面去局域化界證明無條件非漸近高機率上界：
  $$\frac{\big\| \Psi_\eta^{(L)}(\widetilde{K}) - K_* \big\|_\infty}{\kappa_* / k} = O\!\left(\frac{\sigma\sqrt{k\ln(k/\delta)}}{\kappa_*}\right),$$
  達成 $\tilde{\Omega}(\sqrt{k})$ 倍單格去噪增益（對照 BBP 資訊論下界 $\kappa_* \le \sigma\sqrt{k}$）。

### 2.3 `Sp-HTMA`（二分冪等體部稀疏熱帶代數）與齊次預解伴隨橋
- 在 $2(n+1)$ 對偶文字上，規則體部以稀疏熱帶極大 $\max^{\text{sp}}_\tau$ 聚合前提與規則啟用成本 $c_r$，頭部以稀疏熱帶極小 $\min^{\text{sp}}_\tau$ 匯聚同頭規則：
  $$\min^{\text{sp}}_\tau(c) := \min_{p\in\Delta}\left(\langle p, c\rangle + \frac{\tau}{2}\big(\|p\|_2^2 - 1\big)\right), \qquad \max^{\text{sp}}_\tau(z) := -\min^{\text{sp}}_\tau(-z).$$
- 完整覆蓋 **Horn-SAT（含負 3-OR，P-完備）**，具 Danskin $C^1$ 保守梯度（零旋度）、行次隨機 Jacobian（$\|J^{(t)}\|_\infty \le 1$）、對間隙 $\ge \tau$ 之次優誘餌零梯度洩漏，且 $L$ 步一致結晶誤差嚴格受限於與圖規模無關的 $\frac{L\tau}{2}$。
- 算子態全程維持未歸一化 CP-TNI（$0 \le \operatorname{tr}(K_t) \le 1$），經全域 $C^\infty$ 無 $0/0$ 奇異點的**齊次預解伴隨橋**進入邏輯層：
  $$\big(\alpha_\tau(K)\big)(\ell) := M \cdot \frac{\operatorname{tr}(\Pi_{\bar{\ell}}\, K)}{\operatorname{tr}(\Pi_{\bar{\ell}}\, K) + \tau \operatorname{tr}(K) + \tau^2} \;\in\; [0, M].$$
  當 $\tau_{\text{sp}} \ll \tau_\alpha$ 時，跨層多步耦合達成零誤差結晶；若同階則產生精確可解析偏移 $\frac{\frac{1}{4}\tau_{\text{sp}}}{\frac{1}{4}\tau_{\text{sp}}+\tau_\alpha}$。

---

## 三、核心實驗驗證摘要（`experiments/exp1`–`exp7`）

| 實驗 | 核心任務與公平控制 | 關鍵定量結果 |
|---|---|---|
| **Exp-1** (`exp1_endpoint_learnability.py`) | 同等 1-bit 端點監督（零中間標籤、相同 2 層 MLP `13,569` 參、$n=40, m=8$） | `F2_Quad8`: `0.5130` vs. `Cone_Thresh8`: **`0.9982`** / `STMA_Imp8`: **`0.9982`**（10% 雜訊仍達 `0.8487 / 0.8493`） |
| **Exp-2** (`exp2_tropical_drift_and_crystallization.py`) | 軟動態規劃漂移重現、500 組隨機 2-SAT Oracle 與多步結晶 | 精確重現軟 FW 團爆炸（$k=8,\tau=0.5 \to -59.097$）；雙向環 2-SAT **`100.00%`**（500/500）；未見多步結晶 **`1.0000`**（MLP `0.6423`） |
| **Exp-3** (`exp3_irreversible_operators.py`) | `CREO_\bot` 結合律、McWeeny 譜去噪與 $T_6$ $L=1024$ 外推 | 結合律 **`100.0%`**；2% 權重微擾 $L=1024$：`HOC` **`1.000`**（跡誤差 `0.098`）vs. 無約束 RNN `0.513`（誤差 `150,524`） |
| **Exp-4** (`exp4_offdiag_separation.py`) | 純離散 $T_{10}$ vs. $\mathsf{CyclicLock}_q$（$q\in\{5,11,23\}$）非對角分離 | $T_{10}$ 上 `ColStoch` (`1.000`) 追平 `HOC` (`1.000`)；$q=5$ 上 `HOC_d2` 正邊界 `+0.1023`（抹除非對角崩至 `0.00`、`ColStoch_D2` `-0.0160`）；揭露 $q=11,23$ 高頻 BPTT 局部極小值 |
| **Exp-5** (`exp5_sp_htma_and_semantic_parity.py`) | 嚴格同語義多步 Horn+3-OR 學習與 10% 含噪稠密壓力測試（$n=24$） | 壓力測試 `Sp-HTMA` **`0.9928`**（勝 `ST-Softmin` `0.8569`、`LME` `0.7910`）；同語義對決 `Sp-HTMA`（`4,160` 參，`0.9943` / OOD `0.9910`）勝 3 倍參 Transformer、`VSA/HRR`、`ProbCircuit`（小樣本 OOD **`+18.3%`**） |
| **Exp-6** (`exp6_screo_psi_denoising.py`) | 雙層 `S-CREO + Psi_eta` 軟保護、BBP 相變與公理 I5 局部寫入 | 全區間軟誤差 **`0.033–0.063`**（原 McWeeny `0.9925` 全滅），恆定 **`0.70√k`** 增益（$k=256 \to 11.18\times$）；局部寫入 `4` 元素 vs. 稠密 `4,089` 元素 |
| **Exp-7** (`exp7_sctca_closed_loop.py`) | 端到端 3 步 `S-CTCA` 認知閉環與 6 組未見規則組合零樣本泛化（5 seeds） | 僅 **`293` 參**達 **`OOD_Acc = 0.7763`**、**`SoftD_MAE = 0.00000`**，勝外部拼接 `+18.0%`、`DeltaProduct` `+12.1%`、`ColStoch` `+6.4%`、17 倍參 Transformer `+37.2%`、`VSA/HRR` `+40.6%` |

---

## 四、已知誠實限制與開放方向

1. **高頻旋轉 BPTT 優化瓶頸**：低維 `HOC` 在大素數 $\mathsf{CyclicLock}_q$（$q=11,23$）與連續 $SO(2)$ 上雖有精確表達解，但單階段隨機初始化 BPTT 易陷高頻三角局部極小值，需探索頻率課程、譜初始化或對數李代數參數化。
2. **無結構規則算子之規範自由度**：端到端未見規則組合泛化目前為 `0.7763`，引入低秩／規範固定結構化 Rule-as-Data 有望進一步推向 `>0.95`。
3. **計算複雜度硬邊界**：一般非 Horn 3-SAT 在高樹寬下仍受 `LPDO` 虛擬鍵維度 $2^{\Theta(\operatorname{tw})}$ 制約（否則將導致 $\mathsf{P}=\mathsf{NP}$），後續將推進真實神經符號基準（CLUTRR / ProofWriter）之同預算驗證。
