# IEEE Venue Selection & Submission Checklist

**Manuscript:** *Class-Agnostic Non-Autoregressive Object Localization via Dual-Head Adaptation on Florence-2*  
**Format Standard:** `IEEEtran` 2-Column Conference (`\documentclass[conference]{IEEEtran}`, strictly 5 pages technical content + 1 page references = 6 pages max)  
**Last Verified:** 2026-12-26 (via live web search)

---

## 1. Active IEEE & Vision CFP Comparison Table

| Venue | Location & Dates | Verified Submission Deadline | Format & Page Limit | Review Mode & Portal | Fit & Urgency Assessment |
|---|---|---|---|---|---|---|
| **IEEE ICME 2027** | Xiamen, China (Jul 13–17, 2027) | **Dec 30, 2026 (AoE)** | `IEEEtran` 2-col, **6 pages max** (incl. refs) | **Double-blind**; conference portal linked via [`2027.ieeeicme.org`](https://2027.ieeeicme.org/) (CMT / track system) | Top IEEE multimedia flagship; **extreme urgency** (4 days away) |
| **IJCNN 2027** | Cape Town, South Africa (Jun 14–18, 2027) | **Jan 31, 2027 (AoE)** | `IEEEtran` 2-col, **6 pages max** | **Microsoft CMT**; [`ijcnn.org/2027`](https://ijcnn.org/2027) | Strong neural-network & transformer architecture fit; 5-week runway |
| **IEEE ICIP 2027** | Singapore (Nov 29–Dec 3, 2027) | **Mar 31, 2027 (AoE)** *(Rebuttal Jul 7; Notify Aug 6)* | `IEEEtran` 2-col, **5 pages content + 1 page refs only (6 pages max)** | **Double-anonymous (double-blind)**; IEEE SPS portal via [`2027.ieeeicip.org`](https://2027.ieeeicip.org/) | **Best overall fit & quality runway**: premier IEEE Signal Processing vision conference; regional travel (Singapore) |
| **IEEE SMC 2027** | Ho Chi Minh City, Vietnam (Oct 7–10, 2027) | **Apr 15, 2027** *(Notify Jun 30; Final Jul 20)* | `IEEEtran` 2-col, **6 pages** (+2 overlength w/ fee) | **Single-blind**; **PaperPlaza / PaperCept** via [`ieee-smc2027.org`](https://ieee-smc2027.org/) | Strong backup hosted locally in Vietnam; single-blind |
| **IEEE RIVF / KSE / ATC 2027** | Vietnam / Regional | 2026 editions concluded (RIVF Dec 18–20, 2026; KSE Nov 11–14, 2026; ATC Oct 15–17, 2026); 2027 CFPs TBA mid-2027 | `IEEEtran` 2-col | TBA (~May–Sep 2027) | Backup if targeting late-2027 local IEEE proceedings |
| **CVPR / ICCV 2027 Efficient VLM Workshops** | CVPR (Seattle, Jun 20–24, 2027); ICCV (Hong Kong, Oct 3–7, 2027) | Workshop CFPs open Spring 2027 (CVPR workshops notified Dec 2026; ICCV workshop proposals Feb 17, 2027) | CVF LaTeX format (not `IEEEtran`) | OpenReview / CMT per workshop | Optional non-IEEE workshop track |

---

## 2. Recommended Target Venue

- **Primary Recommendation: IEEE ICIP 2027 (Singapore, Deadline: March 31, 2027 AoE)**  
  - *Why ICIP 2027:* Premier IEEE Signal Processing Society flagship for image/vision systems, double-blind peer review with an author rebuttal phase (July 7, 2027), direct geographic proximity (Singapore), and 3 months of runway to polish figures, verify all Gap #1/#2/#5 artifacts, and run thorough camera-ready checks.
- **Immediate Alternative (If Submitting Immediately): IEEE ICME 2027 (Xiamen, Deadline: December 30, 2026 AoE)** or **IJCNN 2027 (Cape Town, Deadline: January 31, 2027 AoE)**.
- **Shared 5+1 Page Format Advantage:** Our `paper_ieee/main.tex` is strictly structured to **5 pages of technical content + 1 page of references (6 pages total)**. This single layout simultaneously satisfies **IEEE ICIP 2027** (`5p content + 1p refs`), **IEEE ICME 2027** (`6p max incl. refs`), and **IJCNN 2027** (`6p max`) without repagination.

---

## 3. Pre-Submission Technical & Formatting Checklist

- [x] **Page Budget:** Total compiled `paper_ieee/main.pdf` is **5 pages** ($\le 6$ pages; technical content concludes on page 4 / top-left page 5, references finish on page 5, compliant with IEEE ICIP 2027, ICME 2027, and IJCNN 2027).
- [x] **Zero Unfilled Placeholders:** All Gap #1, Gap #2, and Gap #5 tables and vector PDF figures are populated directly from `docs/results/density_benchmark_results.json` and `docs/results/ablation_results.json`.
- [x] **Double-Blind Anonymization Check (ICIP / ICME):**
  - [x] `\anonymoustrue` is set in `paper_ieee/main.tex`.
  - [x] No author names, affiliations, emails, or identifying GitHub repository URLs appear in the compiled PDF.
  - [ ] *(Note: For single-blind IEEE SMC 2027, switch to `\anonymousfalse` before compiling.)*
- [x] **Clean LaTeX Build (`build_check.sh`):**
  - [x] `pdflatex` + `bibtex` + `pdflatex` $\times 2$ exited with code `0` on Colab TeXLive (`IEEEtran.cls` V1.8b).
  - [x] Zero undefined references/citations (`[1]`–`[24]` verified) and zero `Overfull \hbox` table overflows.
  - [x] All 6 vector/raster figures verified in `paper_ieee/figures/`.
  - [x] Type 1 fonts embedded (`pdfTeX-1.40.25`, US Letter `612 x 792 pts`).
- [x] **Numeric & Narrative Consistency:**
  - [x] All numbers in `paper_ieee/main.tex` match `phase_1/phase1_log.csv`, `phase_1/linearProj_only/linear_epoch_log.csv`, `phase_2/phase2_log.csv`, `docs/results/density_benchmark_results.json`, and `docs/results/ablation_results.json`.
  - [x] Class-agnostic localization framing (`NUM_CLASSES=2`, visual-only `DetrNarHead`), `focal_alpha=0.75` vs `0.25`, and alignment tax are stated accurately.

---

## 4. Manual Steps Remaining for the User (Portal Submission)

> **Security & Policy Note:** No portal credentials are fabricated or stored, and no automated portal login/submission is performed. Complete these manual steps under your own IEEE/conference account:

1. **Create / Log In to Conference Portal Account:**
   - **ICIP 2027:** Visit `https://2027.ieeeicip.org/` $\rightarrow$ *Call for Papers / Paper Submission* to access the official IEEE SPS submission portal when open.
   - **ICME 2027 / IJCNN 2027:** Log in to the designated **Microsoft CMT** / conference submission portal linked on `https://2027.ieeeicme.org/` or `https://ijcnn.org/2027`.
   - **SMC 2027:** Log in to **PaperPlaza / PaperCept** linked on `https://ieee-smc2027.org/`.
2. **Register Paper Metadata:** Enter title, abstract, keywords, primary/secondary subject areas (e.g., *Object Detection / Vision-Language Models / Deep Learning for Image Processing*), and author list (kept hidden from reviewers during double-blind review).
3. **Upload Double-Blind PDF:** Upload the verified `paper_ieee/main.pdf` (ensure `\anonymoustrue` for ICIP/ICME).
4. **Verify IEEE PDF eXpress Compliance (Upon Acceptance / Camera-Ready):**
   - Switch `\anonymoustrue` $\rightarrow$ `\anonymousfalse` in `paper_ieee/main.tex` and recompile.
   - Run the camera-ready PDF through **IEEE PDF eXpress** using the conference ID provided in the acceptance email.
   - Complete the **IEEE Electronic Copyright Form (eCF)** and final registration/upload click in the portal.
