# AI 原生計算語言與三元雙向認知架構（`Triad-CTCA v3`）

[English](README.md) | **繁體中文 (Traditional Chinese)**

[![DOI](https://zenodo.org/badge/github/1496606109.svg)](https://doi.org/10.5281/zenodo.25294456)
[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0 (Docs)](https://img.shields.io/badge/Docs%20License-CC--BY--4.0-lightgrey.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Version-v1.0.0-brightgreen.svg)](CITATION.cff)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--7049--3295-A6CE39.svg)](https://orcid.org/0009-0006-7049-3295)

> **公開研究設計與初步成果報告（`v1.0.0`）**  
> 閱讀完整可獨立閱讀的英文技術報告：  
> 📄 **[`docs/Triad-CTCA-v3-Research-Design-and-Preliminary-Results.md`](docs/Triad-CTCA-v3-Research-Design-and-Preliminary-Results.md)**  
> 🔗 **Zenodo DOI**：[https://doi.org/10.5281/zenodo.25294456](https://doi.org/10.5281/zenodo.25294456)

> **核心研究問題**  
> *資訊應該以什麼樣的數學形式存在——並藉此解鎖什麼樣的雙向神經架構——才能讓 AI 系統更有效率地學習、推理、儲存知識及進行計算？*

本專案提出一套 **AI 原生計算語言（`S-CTCA` / `Triad-CTCA v3`）** 與與之共生的 **三元雙向認知架構（Triadic Bidirectional Cognitive Architecture）**，在多項式維度的實數矩陣空間內，將連續表示學習、精確代數推理、主動持續記憶、非破壞性觀測解碼與 $O(1)$ 顯存免 BPTT 學習統一於同一個數學基底之中。

```text
          外部世界的資訊
                ↓
        共享編碼器（圖／文字／符號）
                ↓
  AI 原生語言（S-CTCA：Gibbs–Choi / Sparsemax-Tropical / 分層 S-CREO）
                ↕
┌──────────────────────────────────────────────────────────┐
│        雙向潛在動力學（能量鬆弛／樹重權重核心）            │
│             ↕                               ↕            │
│   內生代數推理引擎          ⇄          主動知識記憶        │
│（Hyper-Q-TRW / PH-MON / PMI+）       （Convex-HARM）     │
└──────────────────────────────────────────────────────────┘
                ↓
     非破壞性觀測解碼器（雙層 POVM / Lüders 弱測量）
                ↓
     外部輸出與認知校準（已知／未知／矛盾分離）
```

與傳統單向神經網路（Transformer、RNN、SSM）或純連續潛在預測架構（如 JEPA）不同，本系統中的事實狀態、共享未知關係、條件規則（**規則即資料，Rule-as-Data**）與長期記憶皆原生共存於統一的實數算子代數，並透過 **雙向凸自由能鬆弛、海森堡伴隨回拉（Heisenberg Pullback）與非破壞性 POVM 觀測** 相互作用。

---

## 核心架構創新（`Triad-CTCA v3`）

1. **統一實數算子代數基底（`S-CTCA`）與五條獨立公理（`I1–I5`）**
   - 整合三類多項式維度實數算子原語：**分層 `S-CREO + Psi_eta`**（共享未知資訊表示與保軟三穩態譜去噪）、**`Sp-HTMA`**（具備保守 Danskin 梯度的 P-complete Horn-SAT 熱帶矩陣代數）與 **`LF-COA`**（區域分解 Choi 規則算子與可逆／不可逆通道合成）。
   - 由五條邏輯獨立公理支撐：**I1** 有序雙埠不可逆閉合、**I2** 多項式實算子可實現性與規範等變性、**I3** 保軟三穩態吸引子與 1-Lipschitz 穩定性、**I4** 非對蹠保守次隨機梯度幾何、**I5** 超圖區域分解與 $O(q^2)$ 區域更新。

2. **三元雙向推理核心（`Triad-CTCA v3`）**
   - **非對稱規則的對稱能量抬升（`B-FECA-TRW` & `DefeasibleHyperQTRW`）**：將單向 Horn 與可廢止（defeasible）規則轉化為嚴格凸 **Lieb 量子－古典樹重權重（`Q-TRW`）** 自由能中的對稱禁態哈密頓算符，配合 $O(k)$ 無減法秩一對數空腔訊息傳遞，以單組權重原生支援 **前向演繹、反向否定後件（Modus Tollens）、競爭性溯因、優先權覆寫與自上而下雜訊感知修復**。
   - **歸納式關係幾何（`PMI_+` 關係關聯圖 + 均勻 $\rho$ 正規化）**：在不依賴實體 ID 的嚴格設定下，透過非負點互資訊（`PMI_+`）關係圖進行高階實體－關係雙向推論。
   - **雙層非破壞性觀測解碼（`POVM / Lüders`）**：將任務分類證據與認知不確定性／矛盾度解耦，使局部查詢不會坍縮未觀測共享關聯，並對域外 `Unknown` 與 `Contradiction` 具備高辨別力。

3. **主動雙向知識記憶（`Convex-HARM` + 未歸一化 `SIGReg`）**
   - 以高維 **Sparsemax** 語義鍵路由搭配凸包算子勢能，在雙邊鍵共振邊際保護下將千條干擾規則精確門控至 **嚴格零（`0`）**。
   - 以 `MLP_key(128)` 結合 **未歸一化各向同性高斯正規化（`SIGReg`）**，達成 **100%（64/64）連續無遺忘測試期 I5 寫入**（既有規則 `0/288` 翻轉，`TV = 0`）。

4. **$O(1)$ 顯存免 BPTT 學習相圖與 `CUDA Graph` 加速**
   - 完整測繪 10 種免 BPTT 學習引擎在乾淨、高雜訊與深循環（$T=50$–$100$）下的相圖：**`GMRES-IFT (K=8)`** 在乾淨 OOD 泛化居首（$T=50$ 速度 `4.94×`、顯存省 `5.96×`）；**`RR-IFT Safe`** 在 30% 標籤雜訊下最穩健；**`μPC-Triad`**（免 Jacobian 區域預測編碼）在 $T=50$ 奪得全場最高準確率（`0.4050`，較 BPTT 快 **`10.19×`**、省顯存 **`6.17×`**）；**`O-EP`** 在剛性單調／埠哈密頓動力學（$T=100$）可節省 **`66.0×`** 顯存。
   - 將不動點鬆弛迴圈封裝為 **`CUDA Graph`** 後，可將核心推論加速 **`6.41×–9.57×`**（數值誤差 $\le 4.41\times 10^{-6}$）。

---

## 初步實驗成果總覽（16 項可重現基準）

所有程式（`experiments/exp1`–`exp16`）皆固定隨機種子並附原始 JSON 輸出。詳細的多隨機種子均值 ± 標準差數據與誠實限制分析請見 [`docs/Triad-CTCA-v3-Research-Design-and-Preliminary-Results.md`](docs/Triad-CTCA-v3-Research-Design-and-Preliminary-Results.md) 與 [`experiments/auto_tables.md`](experiments/auto_tables.md)。

| 基準程式 | 公開任務與基線 | 關鍵可驗證結果（多種子） |
|---|---|---|
| **`exp12_kg_strict_full_entity.py`** | 嚴格零洩漏全 14,541 實體 **FB15k-237**（零參數度數基線 `0.0349`）、**UMLS**、**Kinship** 對比 `ULTRA-style`、`NBFNet`、`AdaProp` | **`Triad-CTCA v3 (PMI_+ RelGraph + Unif Rho)`** 在全實體 FB15k-237 奪冠：**`MRR = 0.2010 ± 0.0120`**、`H@10 = 0.3328`（超越 `ULTRA-style` `0.1834`）；**UMLS `0.8741`**、**Kinship `0.7892`**。 |
| **`exp13_jepa_head_to_head.py`** | 正面對決 2025–2026 **JEPA** 系列（`StepJEPA`、`JEPA-Reasoner`、`Inside-JEPA`、`Recurrent-Depth`、`Looped-TF`、`EBT`）於 **CLUTRR-1A/1B (NL)** 與 **ProofWriter OWA** | **CLUTRR-1A ($k=2..4 \to k=5..10$)**：`Pure Triad v3 = 0.6698` / `Full JEPA = 0.6619`（$k=10$ 達 `0.5686`），領先所有 JEPA 基線（`0.3531–0.3882`）達 **`+28–32%`**。**CLUTRR-1B (NL)**：`Triad v3 (Full JEPA)` 奪冠（**`0.2983 ± 0.0444`**），超越 `Recurrent-Depth (0.2740)` 與 `StepJEPA (0.2350)`。*（在 ProofWriter 顯式三元超圖監督下，無約束 56D `Looped-TF`/`EBT`/`StepJEPA` 領先 `Triad v3`，屬明確架構權衡。）* |
| **`exp14_boardgameqa.py`** | 官方 **BoardgameQA** 可廢止推理（`Main-D2`、`OOD-D4`、`Contra-D2`）對比 `BiGRU+Attn`、`Looped-TF`、`EBT`、`StepJEPA` | **`Triad v3 (detached POVM)`** 達 **`Main-D2 = 0.7809`**、**`OOD-D4 = 0.6419`**（可廢止優先權貢獻 `+3.72%`），領先 `BiGRU+Attn` **`+22–37%`**，雙層 POVM 認知比值達 `11×–142×`。*（無約束 56D `Looped-TF`/`EBT` 於主/OOD 準確率仍居前。）* |
| **`exp15_nonbptt_learning.py`** | 10 種免 BPTT 引擎相圖（`BPTT`、`GMRES-IFT`、`RR-IFT Safe`、`μPC-Triad`、`Phantom-IFT`、`O-EP`、`ModHybrid`）涵蓋乾淨、15%/30% 雜訊與 $T=50$ | **`GMRES-IFT (K=8)`**：Clean-OOD 第一（`0.3526`），$T=50$ 快 `4.94×`、省顯存 `5.96×`；**`RR-IFT Safe`**：30% 雜訊第一（`0.3517`）；**`μPC-Triad`**：15% 雜訊第一（`0.3900`）且 **$T=50$ 全場第一（`0.4050`，快 `10.19×`、省顯存 `6.17×`）**。 |
| **`exp16_calibration_i5_cudagraph.py`** | 認知 OOD 校準、64 步連續 I5 寫入（`SIGReg`）與 `CUDA Graph` 加速 | **`64/64`（100%）無遺忘連續寫入**（`min_sin = 0.0524`、`0/288` 翻轉、`TV = 0`）；**`UnkAUROC = 0.9646`**、**`ContraAUROC = 0.9962`**；**`CUDA Graph` 加速 `6.41×–9.57×`**（最大誤差 $\le 4.41\times 10^{-6}$）。 |
| **`exp8`–`exp11`** | 免重訓三向推理、雜訊感知修復、千規則 `Convex-HARM`、$T=100$ `O-EP`、`PH-MON` 與 $\mathsf{CyclicLock}_{11,23}$ | 38 參數 `B-FECA-TRW`：前向 `0.9978`、反向 Modus Tollens `0.8750`、$D=3 \to 10$ 外推 `1.0000`；千規則 `Convex-HARM` `99.90%` 嚴格零門控與 `4.21×` Choi 編譯；$T=100$ `O-EP` 省 `66.0×` 顯存；`MultiScale-Bi` 雙質數 $\mathsf{CyclicLock}$ `10/10` 全破。 |
| **`exp1`–`exp7`** | 同等 1-bit 端點學習分離、熱帶重數漂移、非對角相干性、`S-CREO + Psi_eta` 去噪與閉環 `S-CTCA` | `F2_Quad8` `0.5130` vs. 單調／熱帶 `0.9982`；`S-CREO + Psi_eta` 達 `0.70√k` 去噪（$k=256$ 降噪 `11.18×`）；`Sp-HTMA` `0.9943` / OOD `0.9910`；閉環 `S-CTCA`（293 參數）領先外部拼裝控制器 `+18.0%` 與 17× Transformer `+37.2%`。 |

---

## 作者與引用資訊

- **作者**：Yu-Hao Wu  
- **所屬機構**：National Tsing Hua University, Hsinchu, Taiwan（國立清華大學）  
- **ORCID**：[https://orcid.org/0009-0006-7049-3295](https://orcid.org/0009-0006-7049-3295)  
- **版本**：`v1.0.0`（2026-12-16）  
- **DOI**：[https://doi.org/10.5281/zenodo.25294456](https://doi.org/10.5281/zenodo.25294456)  
- **授權**：程式碼採用 [MIT License](LICENSE)；技術報告與文件採用 [CC-BY-4.0](LICENSE)。

```bibtex
@techreport{wu2026triadctcav3,
  author      = {Wu, Yu-Hao},
  title       = {Triad-CTCA v3: An AI-Native Computational Language and Bidirectional Cognitive Architecture — Research Design and Preliminary Results},
  institution = {National Tsing Hua University},
  address     = {Hsinchu, Taiwan},
  year        = {2026},
  month       = dec,
  version     = {1.0.0},
  doi         = {10.5281/zenodo.25294456},
  url         = {https://github.com/iceca0109/AI-Native-Language}
}
```
