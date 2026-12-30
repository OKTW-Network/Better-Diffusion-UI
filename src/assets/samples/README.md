# 實拍算圖範例（Optional Sample Renders）

本資料夾用來放置未來補上的真實 GPU 算圖範例（`.png` / `.webp` / `.jpg`）。
網站採用自動偵測機制：只要檔名符合頁面中 `<SampleSlot id="..." />` 的 ID，重新 `pnpm build` 後就會自動顯示；若尚未放置檔案，網站會呈現乾淨的提示詞與參數規格銘牌（不會顯示破圖）。

建議檔名清單：

| 檔名（副檔名任意支援 png/webp/jpg） | 對應頁面 | 建議比例 | 建議內容 |
| --- | --- | --- | --- |
| `sampler-ode-vs-sde` | `/features/samplers/` | `16:9` | 相同 prompt 與 seed 下 Euler / ER SDE / RES Multistep 對比拼圖 |
| `cache-comparison` | `/features/cache/` | `16:9` | No Cache vs SeaCache vs SpecKCast 同 seed 品質與耗時對比 |
| `model-sdxl` | `/models/sdxl/` | `1:1` 或 `4:3` | SDXL / v-pred 範例成圖 |
| `model-anima` | `/models/anima/` | `1:1` 或 `4:3` | Anima Standard / 3.8B 動漫插畫範例 |
| `model-moss-image` | `/models/moss-image/` | `1:1` 或 `4:3` | MOSS-Image 範例（含 Skip Layers `[22]` 對比更佳） |
| `model-krea2` | `/models/krea2/` | `1:1` 或 `4:3` | Krea 2 Raw 或 Turbo 範例成圖 |
| `model-z-image` | `/models/z-image/` | `1:1` 或 `4:3` | Z-Image Base 或 Turbo 範例成圖 |
