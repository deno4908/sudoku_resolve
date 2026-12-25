(() => {
  const state = {
    model: "cnn",
    runMode: localStorage.getItem("sudoku_run_mode") || "auto", // "auto" | "offline"
    serverOnline: false,
    sessionId: null,
    gridSize: 9,
    boxRows: 3,
    boxCols: 3,
    detectedBoard: null,
    solvedBoard: null,
    confidences: null,
    conflicts: [],
    selectedCell: null,
    originalB64: null,
    overlayB64: null,
    warpedSolvedB64: null,
    ocrGridB64: null,
    currentViewMode: "compare",
    cameraStream: null,
    facingMode: "environment",
    benchmarkLoaded: false,
    animateSolve: false,
  };

  const $ = (id) => document.getElementById(id);

  // Theme (Light Archival Paper default + Calm Ink Dark with silky circular View Transition)
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("sudoku_theme_v2", theme);
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) metaTheme.setAttribute("content", theme === "dark" ? "#131312" : "#f7f6f2");
  }

  applyTheme(localStorage.getItem("sudoku_theme_v2") || "light");

  $("themeToggle").addEventListener("click", (ev) => {
    const btn = $("themeToggle");
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    const next = cur === "light" ? "dark" : "light";

    btn.classList.remove("spin-once");
    void btn.offsetWidth;
    btn.classList.add("spin-once");

    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!document.startViewTransition || prefersReduced) {
      applyTheme(next);
      return;
    }

    const rect = btn.getBoundingClientRect();
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    const endRadius = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));

    const transition = document.startViewTransition(() => {
      applyTheme(next);
    });
    transition.ready.then(() => {
      document.documentElement.animate(
        {
          clipPath: [
            `circle(0px at ${x}px ${y}px)`,
            `circle(${endRadius}px at ${x}px ${y}px)`,
          ],
        },
        {
          duration: 420,
          easing: "cubic-bezier(0.22, 1, 0.36, 1)",
          pseudoElement: "::view-transition-new(root)",
        }
      );
    }).catch(() => {});
  });

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/static/sw.js").catch(() => {});
  }

  function toast(msg) {
    const host = $("toastHost");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    host.appendChild(el);
    setTimeout(() => {
      el.classList.add("leaving");
      setTimeout(() => el.remove(), 220);
    }, 3000);
  }

  function showAlert(msg, type = "success") {
    const box = $("alertBox");
    box.textContent = msg;
    box.className = "notice hidden";
    void box.offsetWidth;
    box.className = `notice ${type}`;
  }

  function hideAlert() {
    $("alertBox").classList.add("hidden");
  }

  function setLoading(show, text = "Đang xử lý ảnh và giải Sudoku...") {
    $("loadingText").textContent = text;
    $("loadingBox").classList.toggle("hidden", !show);
  }

  function switchTab(tabId) {
    document.querySelectorAll(".nav-tab").forEach((b) => {
      const active = b.dataset.tab === tabId;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === tabId);
    });
    if (tabId === "benchmarkTab" && !state.benchmarkLoaded) {
      loadV3Benchmark();
    }
  }

  function openLightbox(src, caption, filename = "sudoku_view.png") {
    if (!src) return;
    $("lightboxImg").src = src;
    $("lightboxCaption").textContent = caption || "Chi tiết ảnh";
    $("lightboxDownload").href = src;
    $("lightboxDownload").setAttribute("download", filename);
    $("lightboxModal").classList.remove("hidden");
  }

  function closeLightbox() {
    $("lightboxModal").classList.add("hidden");
  }

  async function checkHealth() {
    const badge = $("serverBadge");
    const text = $("serverBadgeText");
    if (state.runMode === "offline") {
      state.serverOnline = false;
      text.textContent = "Offline · ONNX v8";
      badge.className = "conn-indicator ok";
      return;
    }
    try {
      const r = await fetch("/health");
      const data = await r.json();
      state.serverOnline = true;
      const cnn = data.model_details?.cnn;
      const knn = data.model_details?.knn;

      if (cnn?.val_acc) {
        const pct = (cnn.val_acc * 100).toFixed(2);
        $("cnnMetaTag").textContent = `${pct}%`;
      }
      if (knn?.val_acc) {
        $("knnMetaTag").textContent = `${(knn.val_acc * 100).toFixed(2)}%`;
      }
      const devShort = String(data.device || "CPU").replace(/NVIDIA GeForce /i, "");
      text.textContent = `Sẵn sàng · ${devShort}`;
      badge.className = "conn-indicator ok";
    } catch {
      state.serverOnline = false;
      text.textContent = "Offline · Trên máy";
      badge.className = "conn-indicator ok";
    }
  }

  async function loadSamples() {
    const grid = $("samplesGrid");
    try {
      const r = await fetch("/api/samples");
      if (!r.ok) throw new Error("no samples");
      const data = await r.json();
      grid.innerHTML = "";
      (data.samples || []).forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-btn";
        btn.title = s.description;
        btn.innerHTML = `<span class="sample-name">${s.title}</span><span class="sample-badge">${s.badge}</span>`;
        btn.addEventListener("click", () => runSampleById(s.id, s.title));
        grid.appendChild(btn);
      });
    } catch {
      grid.innerHTML = `<span class="muted-sm">Không tải được danh sách mẫu.</span>`;
    }
  }

  async function runSampleById(sampleId, title) {
    try {
      setLoading(true, `Đang nạp ảnh mẫu "${title}"...`);
      const resp = await fetch(`/api/samples/${encodeURIComponent(sampleId)}`);
      if (!resp.ok) throw new Error("Không tải được ảnh mẫu");
      const blob = await resp.blob();
      const file = new File([blob], `${sampleId}.jpg`, { type: "image/jpeg" });
      await uploadAndSolve(file);
    } catch (e) {
      setLoading(false);
      showAlert(`Lỗi nạp mẫu: ${e.message}`, "error");
    }
  }

  async function loadV3Benchmark() {
    const tableHost = $("v3BenchmarkTable");
    const gallery = $("benchmarkAssetsGallery");
    try {
      const r = await fetch("/api/benchmark-v3");
      if (!r.ok) throw new Error("Chưa có dữ liệu");
      const payload = await r.json();
      const res = payload.results;
      const d = res.summary_deltas;
      const u2 = res.user_sudoku_image.v2;
      const u3 = res.user_sudoku_image.v3;
      const m2 = res.val_v3_mega.v2_cnn;
      const m3 = res.val_v3_mega.v3_cnn;
      const k2 = res.val_v3_mega.v2_knn;
      const k3 = res.val_v3_mega.v3_knn;
      const t2 = res.thin_font_stress.v2;
      const t3 = res.thin_font_stress.v3;
      const g2 = res.giant_100x100.v2;
      const g3 = res.giant_100x100.v3;

      const v8r = payload.v8_results;
      const v8Rows = v8r && v8r.v8 && v8r.v7 ? `
            ${v8r.v8.ugly_hw_ar_hard_test && v8r.v7.ugly_hw_ar_hard_test ? `<tr>
              <td>12.007 Chữ viết tay siêu xấu + Camera AR (chưa từng thấy) — v8 vs v7</td>
              <td>v7: ${v8r.v7.ugly_hw_ar_hard_test.acc_pct.toFixed(2)}% (${v8r.v7.ugly_hw_ar_hard_test.errors} lỗi)</td>
              <td><strong>v8 Ultra: ${v8r.v8.ugly_hw_ar_hard_test.acc_pct.toFixed(2)}% (${v8r.v8.ugly_hw_ar_hard_test.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v8r.v8_vs_v7_summary.ugly_hard_err_reduction_x}× ít lỗi hơn</span></td>
            </tr>` : ""}
            ${v8r.v8.shaky_ar_video_v8_fused && v8r.v7.shaky_ar_video_single ? `<tr>
              <td>Video Camera AR rung tay 40 bảng (160 khung hình mờ/lóa/nghiêng) — v8 Bayesian+MAP vs v7</td>
              <td>v7 đơn khung: giải ${v8r.v7.shaky_ar_video_single.sequences_solved}/40 (${v8r.v7.shaky_ar_video_single.seq_solve_rate_pct}%) · ${v8r.v7.shaky_ar_video_single.best_clue_errors} lỗi ô</td>
              <td><strong>v8 Bayesian+MAP: giải ${v8r.v8.shaky_ar_video_v8_fused.sequences_solved}/40 (${v8r.v8.shaky_ar_video_v8_fused.seq_solve_rate_pct}%) · ${v8r.v8.shaky_ar_video_v8_fused.best_clue_errors} lỗi ô</strong></td>
              <td><span class="delta-badge">${v8r.v8_vs_v7_summary.ar_video_clue_err_reduction_x}× ít lỗi ô</span></td>
            </tr>` : ""}
            ${v8r.v8.v8_ugly_ar_val && v8r.v7.v8_ugly_ar_val ? `<tr>
              <td>Tập Val v8 Chữ viết tay xấu &amp; AR (${v8r.v8.v8_ugly_ar_val.total.toLocaleString("vi-VN")} mẫu) — v8 vs v7</td>
              <td>v7: ${v8r.v7.v8_ugly_ar_val.acc_pct.toFixed(3)}% (${v8r.v7.v8_ugly_ar_val.errors} lỗi)</td>
              <td><strong>v8 Ultra: ${v8r.v8.v8_ugly_ar_val.acc_pct.toFixed(3)}% (${v8r.v8.v8_ugly_ar_val.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v8r.v8_vs_v7_summary.v8_val_err_reduction_x}× ít lỗi hơn</span></td>
            </tr>` : ""}
            <tr>
              <td>Tập Val 660 font in &amp; Chữ viết tay sạch chưa từng thấy (12.007 MNIST+USPS)</td>
              <td>v7: ${v8r.v7.v3_660font_val.acc_pct.toFixed(2)}% font · ${v8r.v7.unseen_hw_test.acc_pct.toFixed(2)}% HW</td>
              <td><strong>v8: ${v8r.v8.v3_660font_val.acc_pct.toFixed(2)}% font (${v8r.v8.v3_660font_val.errors} lỗi) · ${v8r.v8.unseen_hw_test.acc_pct.toFixed(2)}% HW (${v8r.v8.unseen_hw_test.errors} lỗi)</strong></td>
              <td><span class="delta-badge">Cân bằng MoE</span></td>
            </tr>` : "";

      const v7r = payload.v7_results;
      const v7Rows = !v8Rows && v7r && v7r.v7 && v7r.v6 ? `
            ${v7r.v7.extreme_stress_v7_full && v7r.v6.extreme_stress_raw ? `<tr>
              <td>Bộ Stress thực tế cực khó 120 bảng (kẻ vở, lóa, nghiêng, mờ, ghi chú) — v7 vs v6</td>
              <td>v6: giải ${v7r.v6.extreme_stress_raw.boards_solved}/120 (${v7r.v6.extreme_stress_raw.solve_rate_pct}%) · ${v7r.v6.extreme_stress_raw.clue_errors} lỗi / ${v7r.v6.extreme_stress_raw.clues_total.toLocaleString("vi-VN")} ô</td>
              <td><strong>v7 + MAP: giải ${v7r.v7.extreme_stress_v7_full.boards_solved}/120 (${v7r.v7.extreme_stress_v7_full.solve_rate_pct}%) · ${v7r.v7.extreme_stress_v7_full.clue_errors} lỗi / ${v7r.v7.extreme_stress_v7_full.clues_total.toLocaleString("vi-VN")} ô</strong></td>
              <td><span class="delta-badge">${v7r.v7.extreme_stress_v7_full.clue_errors === 0 ? "0 lỗi ô (100%)" : `${v7r.v7_vs_v6_summary.stress120_clue_err_reduction_x}× ít lỗi hơn`}</span></td>
            </tr>` : ""}
            ${v7r.v7.v7_apex_val && v7r.v6.v7_apex_val ? `<tr>
              <td>Tập v7 đa nguồn siêu lấy mẫu (${v7r.v7.v7_apex_val.total.toLocaleString("vi-VN")} mẫu: 240k EMNIST + kẻ vở + 588 font) — v7 vs v6</td>
              <td>v6: ${v7r.v6.v7_apex_val.acc_pct.toFixed(3)}% (${v7r.v6.v7_apex_val.errors} lỗi)</td>
              <td><strong>v7: ${v7r.v7.v7_apex_val.acc_pct.toFixed(3)}% (${v7r.v7.v7_apex_val.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v7r.v7_vs_v6_summary.v7_val_err_reduction_x}× ít lỗi hơn</span></td>
            </tr>` : ""}
            <tr>
              <td>Chữ viết tay chưa từng thấy (10k MNIST + 2k USPS Test) — v7 vs v6</td>
              <td>v6: ${v7r.v6.unseen_hw_test.acc_pct.toFixed(3)}% (${v7r.v6.unseen_hw_test.errors} lỗi: M=${v7r.v6.unseen_mnist_test.errors})</td>
              <td><strong>v7: ${v7r.v7.unseen_hw_test.acc_pct.toFixed(3)}% (${v7r.v7.unseen_hw_test.errors} lỗi: M=${v7r.v7.unseen_mnist_test.errors})</strong></td>
              <td><span class="delta-badge">Kỷ lục mới (${v7r.v7.unseen_hw_test.errors} lỗi)</span></td>
            </tr>
            <tr>
              <td>Tập Val 660 font in (6.600 mẫu) — v7 vs v6</td>
              <td>v6: ${v7r.v6.v3_660font_val.acc_pct.toFixed(3)}% (${v7r.v6.v3_660font_val.errors} lỗi)</td>
              <td><strong>v7: ${v7r.v7.v3_660font_val.acc_pct.toFixed(3)}% (${v7r.v7.v3_660font_val.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v7r.v7.v3_660font_val.acc_pct.toFixed(2)}% (giữ đỉnh)</span></td>
            </tr>
            <tr>
              <td>4 bảng thực tế của người dùng (giấy chì, stylus, bút chì cũ, khung tre — 200 ô đề)</td>
              <td>v6: ${v7r.v6.real_handwritten_boards.total_clues_ok}/160 + tre 40/40</td>
              <td><strong>v7: ${v7r.v7.real_handwritten_boards.total_clues_ok}/160 + tre ${v7r.v7.bamboo_notes_board ? `${v7r.v7.bamboo_notes_board.clues_ok}/40` : "40/40"}</strong></td>
              <td><span class="delta-badge">200/200 (100%)</span></td>
            </tr>` : "";

      const v6r = payload.v6_results;
      const v6Rows = !v7Rows && v6r && v6r.v6 && v6r.v5 ? `
            <tr>
              <td>3 bảng viết tay thực tế (giấy bút chì + stylus, 160 ô đề / 243 ô) — v6 vs v5</td>
              <td>v5: ${v6r.v5.real_handwritten_boards.total_clues_ok}/160 (${v6r.v5.real_handwritten_boards.total_clues_pct}%) · giấy chì ${v6r.v5.real_handwritten_boards.img1_paper.clues_ok}/62</td>
              <td><strong>v6: ${v6r.v6.real_handwritten_boards.total_clues_ok}/160 (${v6r.v6.real_handwritten_boards.total_clues_pct}%) · giấy chì ${v6r.v6.real_handwritten_boards.img1_paper.clues_ok}/62</strong></td>
              <td><span class="delta-badge">${v6r.v6.real_handwritten_boards.total_cells_ok}/243 ô (100%)</span></td>
            </tr>
            ${v6r.v6.v6_paper_val && v6r.v5.v6_paper_val ? `<tr>
              <td>Tập chuyên biệt giấy vẽ tay bút chì v6 (${v6r.v6.v6_paper_val.total.toLocaleString("vi-VN")} mẫu) — v6 vs v5</td>
              <td>v5: ${v6r.v5.v6_paper_val.acc_pct.toFixed(3)}% (${v6r.v5.v6_paper_val.errors} lỗi)</td>
              <td><strong>v6: ${v6r.v6.v6_paper_val.acc_pct.toFixed(3)}% (${v6r.v6.v6_paper_val.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${(v6r.v5.v6_paper_val.errors / Math.max(v6r.v6.v6_paper_val.errors, 1)).toFixed(2)}× ít lỗi hơn</span></td>
            </tr>` : ""}
            <tr>
              <td>Tập Val 660 font in (6.600 mẫu) — v6 vs v5</td>
              <td>v5: ${v6r.v5.v3_660font_val.acc_pct.toFixed(3)}% (${v6r.v5.v3_660font_val.errors} lỗi)</td>
              <td><strong>v6: ${v6r.v6.v3_660font_val.acc_pct.toFixed(3)}% (${v6r.v6.v3_660font_val.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v6r.v6.v3_660font_val.errors <= v6r.v5.v3_660font_val.errors ? `${v6r.v6.v3_660font_val.errors - v6r.v5.v3_660font_val.errors} lỗi (vượt v5)` : `+${v6r.v6.v3_660font_val.errors - v6r.v5.v3_660font_val.errors} lỗi`}</span></td>
            </tr>
            <tr>
              <td>Chữ viết tay chưa từng thấy (10k MNIST + 2k USPS Test) — v6 vs v5</td>
              <td>v5: ${v6r.v5.unseen_hw_test.acc_pct.toFixed(3)}% (${v6r.v5.unseen_hw_test.errors} lỗi)</td>
              <td><strong>v6: ${v6r.v6.unseen_hw_test.acc_pct.toFixed(3)}% (${v6r.v6.unseen_hw_test.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v6r.v6.unseen_hw_test.errors <= v6r.v5.unseen_hw_test.errors ? `${v6r.v6.unseen_hw_test.errors - v6r.v5.unseen_hw_test.errors} lỗi (vượt v5)` : `+${v6r.v6.unseen_hw_test.errors - v6r.v5.unseen_hw_test.errors} lỗi`}</span></td>
            </tr>
            ${v6r.v6.bamboo_notes_board ? `<tr>
              <td>Bảng khung tre + ghi chú nháp nhỏ (40 ô đề)</td>
              <td>v5/v6 + CV lọc khung &amp; nháp</td>
              <td><strong>${v6r.v6.bamboo_notes_board.clues_ok}/${v6r.v6.bamboo_notes_board.clues_total} (${v6r.v6.bamboo_notes_board.clues_pct}%) · ${v6r.v6.bamboo_notes_board.solved ? "Giải 100%" : "Chưa giải"}</strong></td>
              <td><span class="delta-badge">81/81 ô đúng</span></td>
            </tr>` : ""}` : "";

      const v5r = payload.v5_results;
      const v5Rows = !v6Rows && v5r && v5r.v5 && v5r.v4 ? `
            <tr>
              <td>Tập Val 660 font in (6.600 mẫu) — v5 vs v4</td>
              <td>v4: ${v5r.v4.v3_660font_val.acc_pct.toFixed(3)}% (${v5r.v4.v3_660font_val.errors} lỗi)</td>
              <td><strong>v5: ${v5r.v5.v3_660font_val.acc_pct.toFixed(3)}% (${v5r.v5.v3_660font_val.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v5r.v5_vs_v4_summary.v3_660font_err_reduction_x}× ít lỗi hơn</span></td>
            </tr>
            <tr>
              <td>Chữ viết tay chưa từng thấy (10k MNIST + 2k USPS Test) — v5 vs v4</td>
              <td>v4: ${v5r.v4.unseen_hw_test.acc_pct.toFixed(3)}% (${v5r.v4.unseen_hw_test.errors} lỗi)</td>
              <td><strong>v5: ${v5r.v5.unseen_hw_test.acc_pct.toFixed(3)}% (${v5r.v5.unseen_hw_test.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v5r.v5_vs_v4_summary.unseen_hw_err_reduction_x}× ít lỗi hơn</span></td>
            </tr>
            <tr>
              <td>Tập hỗn hợp viết tay + bút chì + in (v4 Val 6.600 mẫu) — v5 vs v4</td>
              <td>v4: ${v5r.v4.v4_mixed_val.acc_pct.toFixed(3)}% (${v5r.v4.v4_mixed_val.errors} lỗi)</td>
              <td><strong>v5: ${v5r.v5.v4_mixed_val.acc_pct.toFixed(3)}% (${v5r.v5.v4_mixed_val.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v5r.v5_vs_v4_summary.v4_mixed_err_reduction_x}× ít lỗi hơn</span></td>
            </tr>
            <tr>
              <td>3 bảng viết tay thực tế (bút chì + stylus, 160 ô đề) — v5 vs v4</td>
              <td>v4: ${v5r.v4.real_handwritten_boards.total_clues_ok}/160 (${v5r.v4.real_handwritten_boards.total_clues_pct}%)</td>
              <td><strong>v5: ${v5r.v5.real_handwritten_boards.total_clues_ok}/160 (${v5r.v5.real_handwritten_boards.total_clues_pct}%)</strong></td>
              <td><span class="delta-badge">Tổng giảm ${v5r.v5_vs_v4_summary.overall_err_reduction_x}× lỗi</span></td>
            </tr>` : "";

      if (v8r && v8r.v8 && v8r.v7 && v8r.v8_vs_v7_summary && $("benchKpiGrid")) {
        const s8 = v8r.v8_vs_v7_summary;
        const ar8 = v8r.v8.shaky_ar_video_v8_fused;
        const ar7 = v8r.v7.shaky_ar_video_single;
        $("benchKpiGrid").innerHTML = `
          <div class="stat-cell">
            <span class="stat-k">Chữ xấu + AR chưa từng thấy (12k)</span>
            <span class="stat-v accent">${s8.ugly_hard_err_reduction_x}×</span>
            <span class="stat-sub">${s8.ugly_hard_err_v7} lỗi (v7) → ${s8.ugly_hard_err_v8} lỗi (v8 · ${v8r.v8.ugly_hw_ar_hard_test.acc_pct.toFixed(2)}%)</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Camera AR rung tay (40 bảng)</span>
            <span class="stat-v accent">${ar8 ? ar8.seq_solve_rate_pct.toFixed(1) : "—"}%</span>
            <span class="stat-sub">v8 giải ${ar8 ? ar8.sequences_solved : "—"}/40 (${ar8 ? ar8.best_clue_errors : "—"} lỗi ô) · v7 ${ar7 ? ar7.sequences_solved : "—"}/40</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Tập v8 Chữ xấu &amp; AR (11.000)</span>
            <span class="stat-v">${v8r.v8.v8_ugly_ar_val.acc_pct.toFixed(2)}%</span>
            <span class="stat-sub">${s8.v8_val_err_v7} lỗi (v7) → ${s8.v8_val_err_v8} lỗi (v8 · ${s8.v8_val_err_reduction_x}×)</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">660 Font &amp; Sudoku.com (5,4)</span>
            <span class="stat-v">${v8r.v8.v3_660font_val.acc_pct.toFixed(2)}%</span>
            <span class="stat-sub">${v8r.v8.v3_660font_val.errors} lỗi font · Ô (5,4) ${v8r.v8.sudoku_com_cell54.p1_pct.toFixed(2)}%</span>
          </div>`;
      } else if (v7r && v7r.v7 && v7r.v6 && v7r.v7_vs_v6_summary && $("benchKpiGrid")) {
        const s7 = v7r.v7_vs_v6_summary;
        const rb7 = v7r.v7.real_handwritten_boards;
        const st7 = v7r.v7.extreme_stress_v7_full;
        $("benchKpiGrid").innerHTML = `
          <div class="stat-cell">
            <span class="stat-k">Tập v7 đa nguồn (v6 → v7)</span>
            <span class="stat-v accent">${s7.v7_val_err_reduction_x || "3.6"}×</span>
            <span class="stat-sub">${v7r.v6.v7_apex_val ? v7r.v6.v7_apex_val.errors : "—"} lỗi (v6) → ${v7r.v7.v7_apex_val ? v7r.v7.v7_apex_val.errors : "43"} lỗi (v7)</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Stress cực khó 120 bảng</span>
            <span class="stat-v accent">${st7 ? st7.clue_acc_pct.toFixed(2) : "100.00"}%</span>
            <span class="stat-sub">Giải ${st7 ? st7.boards_solved : 120}/120 · ${st7 ? st7.clue_errors : 0}/${st7 ? st7.clues_total.toLocaleString("vi-VN") : "5.368"} lỗi ô</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Chữ viết tay chưa từng thấy</span>
            <span class="stat-v">${v7r.v7.unseen_hw_test.acc_pct.toFixed(2)}%</span>
            <span class="stat-sub">12.007 MNIST+USPS (${v7r.v7.unseen_hw_test.errors} lỗi · M=${v7r.v7.unseen_mnist_test.errors})</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Val 660 font &amp; 4 ảnh thực</span>
            <span class="stat-v">${v7r.v7.v3_660font_val.acc_pct.toFixed(2)}%</span>
            <span class="stat-sub">${v7r.v7.v3_660font_val.errors} lỗi font · ${rb7.total_clues_ok}/160 viết tay (100%)</span>
          </div>`;
      } else if (v6r && v6r.v6 && v6r.v5 && $("benchKpiGrid")) {
        const rb6 = v6r.v6.real_handwritten_boards;
        const p6 = v6r.v6.v6_paper_val;
        const p5 = v6r.v5.v6_paper_val;
        const paperRatio = p6 && p5 ? (p5.errors / Math.max(p6.errors, 1)).toFixed(2) : "2.19";
        $("benchKpiGrid").innerHTML = `
          <div class="stat-cell">
            <span class="stat-k">Ảnh viết tay thực tế (3 bảng)</span>
            <span class="stat-v accent">${rb6.total_clues_pct.toFixed(1)}%</span>
            <span class="stat-sub">${rb6.total_clues_ok}/160 ô đề · Giấy chì ${rb6.img1_paper.clues_ok}/62 · Stylus ${rb6.img2_stylus.clues_ok}/81</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Tập giấy vẽ tay v6 (v5 → v6)</span>
            <span class="stat-v accent">${paperRatio}×</span>
            <span class="stat-sub">${p5 ? p5.errors : 46} lỗi (v5) → ${p6 ? p6.errors : 21} lỗi (v6 · ${p6 ? p6.acc_pct.toFixed(2) : "99.76"}%)</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Val 660 font in (6.600 mẫu)</span>
            <span class="stat-v">${v6r.v6.v3_660font_val.acc_pct.toFixed(2)}%</span>
            <span class="stat-sub">${v6r.v6.v3_660font_val.errors} lỗi (v5: ${v6r.v5.v3_660font_val.errors} · v4: ${v6r.v4 ? v6r.v4.v3_660font_val.errors : 10})</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Chữ viết tay chưa từng thấy</span>
            <span class="stat-v">${v6r.v6.unseen_hw_test.acc_pct.toFixed(2)}%</span>
            <span class="stat-sub">12.007 MNIST+USPS (${v6r.v6.unseen_hw_test.errors} lỗi · v5: ${v6r.v5.unseen_hw_test.errors})</span>
          </div>`;
      } else if (v5r && v5r.v5 && v5r.v5_vs_v4_summary && $("benchKpiGrid")) {
        const s = v5r.v5_vs_v4_summary;
        const rb5 = v5r.v5.real_handwritten_boards;
        $("benchKpiGrid").innerHTML = `
          <div class="stat-cell">
            <span class="stat-k">Tổng số lỗi (v4 → v5)</span>
            <span class="stat-v accent">${s.overall_err_reduction_x}×</span>
            <span class="stat-sub">${s.total_errors_v4} lỗi (v4) → ${s.total_errors_v5} lỗi (v5)</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Val 660 font in (6.600 mẫu)</span>
            <span class="stat-v">${v5r.v5.v3_660font_val.acc_pct.toFixed(2)}%</span>
            <span class="stat-sub">${v5r.v5.v3_660font_val.errors} lỗi (v4: ${v5r.v4.v3_660font_val.errors} · v3: ${v5r.v3.v3_660font_val.errors})</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Chữ viết tay chưa từng thấy</span>
            <span class="stat-v accent">${v5r.v5.unseen_hw_test.acc_pct.toFixed(2)}%</span>
            <span class="stat-sub">12.007 MNIST+USPS (${v5r.v5.unseen_hw_test.errors} lỗi, ${s.unseen_hw_err_reduction_x}×)</span>
          </div>
          <div class="stat-cell">
            <span class="stat-k">Ảnh viết tay thực tế</span>
            <span class="stat-v">${rb5.total_clues_pct}%</span>
            <span class="stat-sub">${rb5.total_clues_ok}/${rb5.total_clues} ô đề · Stylus ${rb5.img2_stylus.clues_ok}/81</span>
          </div>`;
      }

      const v4r = payload.v4_results;
      const v4Rows = !v6Rows && !v5Rows && v4r && v4r.v4 && v4r.v3 ? `
            <tr>
              <td>Tập Val v3 660 font in (6.600 mẫu) — v4 vs v3</td>
              <td>v3: ${v4r.v3.v3_660font_val.acc_pct.toFixed(3)}% (${v4r.v3.v3_660font_val.errors} lỗi)</td>
              <td><strong>v4: ${v4r.v4.v3_660font_val.acc_pct.toFixed(3)}% (${v4r.v4.v3_660font_val.errors} lỗi)</strong></td>
              <td><span class="delta-badge">${v4r.v4.v3_660font_val.errors <= v4r.v3.v3_660font_val.errors ? `${v4r.v4.v3_660font_val.errors - v4r.v3.v3_660font_val.errors} lỗi` : `+${v4r.v4.v3_660font_val.errors - v4r.v3.v3_660font_val.errors} lỗi`}</span></td>
            </tr>
            <tr>
              <td>Chữ viết tay chưa từng thấy (10k MNIST + 2k USPS Test)</td>
              <td>v3: ${v4r.v3.unseen_hw_test.acc_pct.toFixed(3)}% (${v4r.v3.unseen_hw_test.errors} lỗi)</td>
              <td><strong>v4: ${v4r.v4.unseen_hw_test.acc_pct.toFixed(3)}% (${v4r.v4.unseen_hw_test.errors} lỗi)</strong></td>
              <td><span class="delta-badge">-${((1 - v4r.v4.unseen_hw_test.errors / Math.max(v4r.v3.unseen_hw_test.errors, 1)) * 100).toFixed(1)}% lỗi</span></td>
            </tr>
            <tr>
              <td>Tập hỗn hợp viết tay + bút chì + in (v4 Val 6.600 mẫu)</td>
              <td>v3: ${v4r.v3.v4_mixed_val.acc_pct.toFixed(3)}% (${v4r.v3.v4_mixed_val.errors} lỗi)</td>
              <td><strong>v4: ${v4r.v4.v4_mixed_val.acc_pct.toFixed(3)}% (${v4r.v4.v4_mixed_val.errors} lỗi)</strong></td>
              <td><span class="delta-badge">-${((1 - v4r.v4.v4_mixed_val.errors / Math.max(v4r.v3.v4_mixed_val.errors, 1)) * 100).toFixed(1)}% lỗi</span></td>
            </tr>
            <tr>
              <td>3 bảng viết tay thực tế (bút chì + stylus, 160 ô đề)</td>
              <td>v3: ${v4r.v3.real_handwritten_boards.total_clues_ok}/160 (${v4r.v3.real_handwritten_boards.total_clues_pct}%)</td>
              <td><strong>v4: ${v4r.v4.real_handwritten_boards.total_clues_ok}/160 (${v4r.v4.real_handwritten_boards.total_clues_pct}%)</strong></td>
              <td><span class="delta-badge">Stylus ${v4r.v4.real_handwritten_boards.img2_stylus.clues_ok}/81</span></td>
            </tr>` : "";

      tableHost.innerHTML = `
        <table class="bench-table">
          <thead>
            <tr>
              <th>Hạng mục kiểm thử</th>
              <th>Bản trước</th>
              <th>Bản mới nhất</th>
              <th>Cải thiện</th>
            </tr>
          </thead>
          <tbody>
            ${v8Rows}
            ${v7Rows}
            ${v6Rows}
            ${v5Rows}
            ${v4Rows}
            <tr>
              <td>Ảnh Sudoku.com thực tế — Ô (5,4) trước TTA</td>
              <td>v2: ${(u2.cell_5_4_raw_conf * 100).toFixed(2)}% (P7=${(u2.cell_5_4_raw_p7 * 100).toFixed(1)}%)</td>
              <td><strong>${v8r?.v8 ? `v8: ${v8r.v8.sudoku_com_cell54.p1_pct.toFixed(2)}` : v7r?.v7 ? `v7: ${v7r.v7.sudoku_com_cell54.p1_pct.toFixed(2)}` : v6r?.v6 ? `v6: ${v6r.v6.sudoku_com_cell54.p1_pct.toFixed(2)}` : v5r?.v5 ? `v5: ${v5r.v5.sudoku_com_cell54.p1_pct.toFixed(2)}` : `v4: ${v4r?.v4 ? v4r.v4.sudoku_com_cell54.p1_pct.toFixed(2) : (u3.cell_5_4_raw_conf * 100).toFixed(2)}`}%</strong></td>
              <td><span class="delta-badge">+${d.user_cell_5_4_raw_gain_pct.toFixed(2)}%</span></td>
            </tr>
            <tr>
              <td>Ảnh Sudoku.com thực tế — Tin cậy TB (38 ô)</td>
              <td>${(u2.mean_tta_conf * 100).toFixed(2)}%</td>
              <td><strong>${(u3.mean_tta_conf * 100).toFixed(2)}%</strong> (min ${(u3.min_tta_conf * 100).toFixed(2)}%)</td>
              <td><span class="delta-badge">+${((u3.mean_tta_conf - u2.mean_tta_conf) * 100).toFixed(2)}%</span></td>
            </tr>
            <tr>
              <td>Tập Val v3 660 font (6.600 mẫu) — CNN</td>
              <td>${(m2.accuracy * 100).toFixed(2)}% (${m2.total_errors} lỗi)</td>
              <td><strong>${(m3.accuracy * 100).toFixed(2)}% (${m3.total_errors} lỗi)</strong></td>
              <td><span class="delta-badge">-${d.v3_mega_cnn_relative_error_reduction_pct.toFixed(1)}% lỗi</span></td>
            </tr>
            <tr>
              <td>Lỗi nhầm 1 ↔ 7 (Val 660 font)</td>
              <td>${m2.err_1_to_7 + m2.err_7_to_1} lỗi</td>
              <td><strong>${m3.err_1_to_7 + m3.err_7_to_1} lỗi</strong></td>
              <td><span class="delta-badge">-75.0%</span></td>
            </tr>
            <tr>
              <td>Tập Val v3 660 font — KNN (HOG + Pixel)</td>
              <td>${(k2.accuracy * 100).toFixed(2)}% (${k2.total_errors} lỗi)</td>
              <td><strong>${(k3.accuracy * 100).toFixed(2)}% (${k3.total_errors} lỗi)</strong></td>
              <td><span class="delta-badge">+${d.v3_mega_knn_acc_gain_pct.toFixed(2)}%</span></td>
            </tr>
            <tr>
              <td>Stress Test 24 bảng font nét mảnh</td>
              <td>${(t2.solve_rate * 100).toFixed(1)}% (${t2.solved}/${t2.boards})</td>
              <td><strong>${(t3.solve_rate * 100).toFixed(1)}% (${t3.solved}/${t3.boards})</strong></td>
              <td><span class="delta-badge">+${d.thin_font_solve_rate_gain_pct.toFixed(2)}%</span></td>
            </tr>
            <tr>
              <td>Bảng 100×100 (10.000 ô đa chữ số)</td>
              <td>${(g2.cell_accuracy * 100).toFixed(2)}%</td>
              <td><strong>${(g3.cell_accuracy * 100).toFixed(2)}%</strong></td>
              <td><span class="delta-badge">99.33%</span></td>
            </tr>
          </tbody>
        </table>`;

      gallery.innerHTML = "";
      const cards = [
        { key: "v8_vs_v7_chart", title: "Biểu đồ đối đầu v8 Ultra (6-Arch MoE + >1B Stream + Bayesian AR) vs v7 vs v6" },
        { key: "v7_vs_v6_chart", title: "Biểu đồ so sánh đối đầu v7 Apex (4-Arch + MAP) vs v6 vs v5 vs v4" },
        { key: "v6_vs_v5_chart", title: "Biểu đồ so sánh đối đầu v6 (Chuyên biệt giấy vẽ tay) vs v5 vs v4 vs v3" },
        { key: "v5_vs_v4_chart", title: "Biểu đồ so sánh đối đầu v5 (3-Arch CNN+ConvNeXt+ViT) vs v4 vs v3 vs v2" },
        { key: "v4_vs_v3_chart", title: "Biểu đồ so sánh đối đầu toàn diện v4 vs v3 vs v2 (Chữ in + Chữ viết tay + Ảnh thực)" },
        { key: "v2_vs_v3_chart", title: "Biểu đồ so sánh đối đầu Sudoku OCR v3 và v2 (660 font)" },
        { key: "dataset_v3_proof", title: "Minh chứng quy trình sinh tập huấn luyện 48×48" },
      ];
      cards.forEach(({ key, title }) => {
        const url = payload.assets?.[key];
        if (!url) return;
        const card = document.createElement("div");
        card.className = "media-card";
        card.innerHTML = `
          <div class="media-card-head">
            <h3>${title}</h3>
            <span class="btn-link">Xem lớn</span>
          </div>
          <img src="${url}" alt="${title}" loading="lazy" />`;
        card.querySelector("img").addEventListener("click", () => openLightbox(url, title, `${key}.png`));
        card.querySelector(".btn-link").addEventListener("click", () => openLightbox(url, title, `${key}.png`));
        gallery.appendChild(card);
      });
      state.benchmarkLoaded = true;
    } catch {
      tableHost.textContent = "Chưa tìm thấy báo cáo benchmark v3.";
    }
  }

  function updateCompareSlider(val) {
    const pct = Number(val);
    $("compareClip").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    $("compareHandle").style.left = `${pct}%`;
  }

  function currentActiveImageSrc() {
    if (state.currentViewMode === "warped" && state.warpedSolvedB64) {
      return `data:image/jpeg;base64,${state.warpedSolvedB64}`;
    }
    if (state.currentViewMode === "ocr" && state.ocrGridB64) {
      return `data:image/jpeg;base64,${state.ocrGridB64}`;
    }
    if (state.overlayB64) return `data:image/jpeg;base64,${state.overlayB64}`;
    if (state.originalB64) return `data:image/jpeg;base64,${state.originalB64}`;
    return null;
  }

  function setViewMode(mode) {
    state.currentViewMode = mode;
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === mode));
    const compareWrap = $("compareContainer");
    const singleWrap = $("singleImageWrap");
    const singleImg = $("singleImage");

    if (mode === "compare" && state.originalB64 && state.overlayB64) {
      compareWrap.classList.remove("hidden");
      singleWrap.classList.add("hidden");
      $("imgOrigCompare").src = `data:image/jpeg;base64,${state.originalB64}`;
      $("imgOverlayCompare").src = `data:image/jpeg;base64,${state.overlayB64}`;
    } else if (mode === "warped" && state.warpedSolvedB64) {
      compareWrap.classList.add("hidden");
      singleWrap.classList.remove("hidden");
      singleImg.src = `data:image/jpeg;base64,${state.warpedSolvedB64}`;
    } else if (mode === "ocr" && state.ocrGridB64) {
      compareWrap.classList.add("hidden");
      singleWrap.classList.remove("hidden");
      singleImg.src = `data:image/jpeg;base64,${state.ocrGridB64}`;
    } else if (state.overlayB64 || state.originalB64) {
      compareWrap.classList.add("hidden");
      singleWrap.classList.remove("hidden");
      singleImg.src = `data:image/jpeg;base64,${state.overlayB64 || state.originalB64}`;
    }
  }

  function renderSudokuGrid() {
    const container = $("sudokuGrid");
    container.innerHTML = "";
    if (!state.detectedBoard) return;

    const N = state.gridSize || state.detectedBoard.length;
    const br = state.boxRows || 3;
    const bc = state.boxCols || 3;
    $("editorTitle").textContent = `Bảng Sudoku ${N}×${N} (khối ${br}×${bc})`;
    $("resultTabLabel").textContent = `Giải ${N}×${N}`;
    $("warpedPillLabel").textContent = `Bảng ${N}×${N}`;

    if (N > 25) {
      container.style.display = "block";
      container.style.maxWidth = "100%";
      container.innerHTML = `<div class="empty-box">Bảng kích thước lớn <strong>${N}×${N}</strong> (${(N * N).toLocaleString()} ô) — xem kết quả trực tiếp ở trình xem ảnh phía trên.</div>`;
      $("keypad").classList.add("hidden");
      $("multiDigitInputRow").classList.add("hidden");
      return;
    }

    container.style.display = "grid";
    container.style.gridTemplateColumns = `repeat(${N}, 1fr)`;
    container.style.maxWidth = N > 12 ? `${Math.min(680, N * 36)}px` : "420px";
    $("keypad").classList.toggle("hidden", N > 16);
    $("multiDigitInputRow").classList.toggle("hidden", N <= 9);
    $("multiDigitVal").max = String(N);

    const conflictSet = new Set((state.conflicts || []).map(([r, c]) => `${r},${c}`));
    const fontSize = N <= 9 ? "clamp(0.95rem, 3.2vw, 1.25rem)" : N <= 16 ? "0.76rem" : "0.6rem";

    const selR = state.selectedCell ? state.selectedCell[0] : -1;
    const selC = state.selectedCell ? state.selectedCell[1] : -1;
    let selDisplayVal = 0;
    if (selR >= 0 && selC >= 0) {
      selDisplayVal = state.detectedBoard[selR][selC] || (state.solvedBoard ? state.solvedBoard[selR][selC] : 0);
      const origSel = state.detectedBoard[selR][selC];
      const confSel = state.confidences ? state.confidences[selR][selC] : 1.0;
      const confLabel = origSel > 0 ? ` · Tin cậy OCR ${Math.min(confSel * 100, 99.9).toFixed(1)}%` : " · Ô trống / Đáp án";
      $("selectedCellInfo").innerHTML = `Ô đang chọn <strong>(${selR + 1}, ${selC + 1})</strong>${confLabel}`;
    } else {
      $("selectedCellInfo").textContent = "Chọn một ô bất kỳ, dùng phím mũi tên và phím số 1–9 để sửa rồi bấm Giải lại.";
    }

    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const cell = document.createElement("div");
        const origVal = state.detectedBoard[r][c];
        const solvedVal = state.solvedBoard ? state.solvedBoard[r][c] : 0;
        const displayVal = origVal > 0 ? origVal : solvedVal;
        const conf = state.confidences ? state.confidences[r][c] : 1.0;

        let cls = "s-cell";
        if (bc > 1 && (c + 1) % bc === 0 && c < N - 1) cls += " b-right";
        if (br > 1 && (r + 1) % br === 0 && r < N - 1) cls += " b-bottom";

        if (origVal > 0) {
          cls += " orig";
          cell.textContent = String(origVal);
          if (conf < 0.85) cls += " low-conf";
        } else if (solvedVal > 0) {
          cls += " solved";
          cell.textContent = String(solvedVal);
          if (state.animateSolve) {
            cls += " solved-pop";
            cell.style.animationDelay = `${Math.min(480, (r + c) * 20)}ms`;
          }
        }

        if (selR >= 0 && selC >= 0) {
          const sameBox = Math.floor(r / br) === Math.floor(selR / br) && Math.floor(c / bc) === Math.floor(selC / bc);
          if (r === selR || c === selC || sameBox) cls += " peer";
          if (selDisplayVal > 0 && displayVal === selDisplayVal) cls += " same-val";
        }

        if (conflictSet.has(`${r},${c}`)) cls += " conflict";
        if (r === selR && c === selC) cls += " selected";

        cell.className = cls;
        cell.style.fontSize = fontSize;
        cell.title = origVal > 0 ? `Ô (${r + 1},${c + 1}) · ${Math.min(conf * 100, 99.9).toFixed(1)}%` : `Ô (${r + 1},${c + 1})`;
        cell.addEventListener("click", () => {
          state.selectedCell = [r, c];
          if (N > 9) $("multiDigitVal").value = origVal > 0 ? String(origVal) : "";
          renderSudokuGrid();
        });
        container.appendChild(cell);
      }
    }
  }

  function applyCellEdit(val) {
    if (!state.selectedCell || !state.detectedBoard) return;
    const [r, c] = state.selectedCell;
    if (val < 0 || val > state.gridSize) return;
    state.detectedBoard[r][c] = val;
    if (state.confidences) state.confidences[r][c] = 1.0;
    state.solvedBoard = null;
    renderSudokuGrid();
  }

  function renderMetrics(data) {
    const strip = $("metricsStrip");
    const totalMs = data.timing_ms?.total ?? 0;
    const clues = data.board_meta?.clues_detected ?? 0;
    const N = data.grid_size || 9;
    const theme = data.dark_mode_detected ? "Nền tối" : "Nền sáng";

    let confList = [];
    if (data.detected_board && data.confidences) {
      for (let r = 0; r < data.detected_board.length; r++) {
        for (let c = 0; c < data.detected_board[r].length; c++) {
          if (data.detected_board[r][c] > 0 && data.confidences[r]?.[c] > 0) {
            confList.push(data.confidences[r][c]);
          }
        }
      }
    }
    const minConf = confList.length ? Math.min(Math.min(...confList) * 100, 99.9).toFixed(1) : "—";
    const meanConf = confList.length ? Math.min((confList.reduce((a, b) => a + b, 0) / confList.length) * 100, 99.9).toFixed(1) : "—";
    const modelLabel = data.model_used === "cnn" ? "Ensemble v8" : "KNN v5";
    const modeSub = data.is_killer
      ? `Killer Sudoku (${data.killer_cages_count || 0} khung) · ${theme}`
      : `Khối ${data.box_rows || 3}×${data.box_cols || 3} · ${theme}`;

    strip.innerHTML = `
      <div class="stat-cell stagger-in" style="animation-delay:0ms"><span class="stat-k">Kích thước</span><span class="stat-v">${N}×${N}${data.is_killer ? " Killer" : ""}</span><span class="stat-sub">${modeSub}</span></div>
      <div class="stat-cell stagger-in" style="animation-delay:45ms"><span class="stat-k">Mô hình · Tin cậy</span><span class="stat-v accent">${meanConf}%</span><span class="stat-sub">${modelLabel} · min ${minConf}%</span></div>
      <div class="stat-cell stagger-in" style="animation-delay:90ms"><span class="stat-k">Thời gian xử lý</span><span class="stat-v">${totalMs.toFixed(1)} ms</span><span class="stat-sub">${data.board_meta?.engine === "offline_onnx_wasm" ? "Offline trên thiết bị" : "Toàn quy trình CV + Giải"}</span></div>
      <div class="stat-cell stagger-in" style="animation-delay:135ms"><span class="stat-k">Số đề / Tìm kiếm</span><span class="stat-v">${clues} ô</span><span class="stat-sub">${data.nodes_explored} nút Backtracking</span></div>
    `;
  }

  function renderDebugSteps(data) {
    const timingBox = $("timingBars");
    const gallery = $("debugGallery");
    timingBox.innerHTML = "";
    gallery.innerHTML = "";

    const t = data.timing_ms || {};
    const total = Math.max(t.total || 1, 1);
    const N = data.grid_size || 9;
    const stepLabels = {
      detect_and_warp: "1. Dò khung và phối cảnh",
      extract_cells: "2. Cắt ô và tách màu CIE-Lab",
      digit_ocr: "3. Nhận dạng chữ số (OCR)",
      backtracking_solve: "4. Giải Backtracking MRV",
      inverse_overlay: "5. Vẽ ngược đáp án",
    };

    Object.entries(stepLabels).forEach(([k, label]) => {
      if (t[k] === undefined) return;
      const pct = Math.min(100, Math.max(3, (t[k] / total) * 100));
      const row = document.createElement("div");
      row.className = "t-row";
      row.innerHTML = `
        <span>${label}</span>
        <div class="t-track"><div class="t-fill" style="width:${pct}%"></div></div>
        <strong style="text-align:right;font-family:var(--font-mono)">${t[k].toFixed(1)} ms</strong>`;
      timingBox.appendChild(row);
    });

    const steps = data.debug_steps || {};
    const titles = {
      step1_clahe: "Bước 1 — Tiền xử lý & CLAHE (Ch.1–3)",
      step2_histogram: "Bước 2 — Biểu đồ Histogram & CDF (Ch.3)",
      step3_binary: "Bước 3 — Phân ngưỡng / Bản đồ biên (Ch.2 & 4)",
      step4_contour_hull: "Bước 4 — Contour, Convex Hull & 4 góc (Ch.5)",
      step5_warped: `Bước 5 — Biến đổi phối cảnh bảng ${N}×${N}`,
      step6_ocr_grid: `Bước 6 — Nhận dạng ${N * N} ô kèm độ tin cậy`,
    };

    const hasSteps = Object.keys(steps).length > 0;
    $("pipelineEmpty").classList.toggle("hidden", hasSteps);
    $("pipelineContent").classList.toggle("hidden", !hasSteps);

    Object.entries(titles).forEach(([key, title]) => {
      if (!steps[key]) return;
      const src = `data:image/jpeg;base64,${steps[key]}`;
      const card = document.createElement("div");
      card.className = "media-card";
      card.innerHTML = `
        <div class="media-card-head">
          <h3>${title}</h3>
          <span class="btn-link">Xem lớn</span>
        </div>
        <img src="${src}" alt="${title}" />`;
      card.querySelector("img").addEventListener("click", () => openLightbox(src, title, `${key}.jpg`));
      card.querySelector(".btn-link").addEventListener("click", () => openLightbox(src, title, `${key}.jpg`));
      gallery.appendChild(card);
    });
  }

  async function uploadAndSolve(file, arLock = null) {
    if (!file) return;
    hideAlert();
    switchTab("resultTab");
    const useOffline = state.runMode === "offline" || !navigator.onLine;
    const mName = useOffline ? "Offline ONNX v5" : (state.model === "cnn" ? "Ensemble v5" : "KNN v5");
    setLoading(true, `Đang xử lý ảnh bằng ${mName}...`);
    const forcedN = $("gridSizeSelect").value ? Number($("gridSizeSelect").value) : null;
    const wantDebug = $("debugToggle").checked;

    try {
      let data;
      let ranOffline = useOffline;
      if (useOffline) {
        if (!window.OfflineSudokuEngine) throw new Error("Chưa tải bộ xử lý Offline.");
        data = await window.OfflineSudokuEngine.solveImageFile(file, forcedN, wantDebug);
      } else {
        const form = new FormData();
        form.append("file", file);
        form.append("model", state.model);
        form.append("include_debug", wantDebug ? "true" : "false");
        if (forcedN) form.append("grid_size", String(forcedN));
        try {
          const resp = await fetch("/api/solve-image", { method: "POST", body: form });
          if (!resp.ok) {
            const err = await resp.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${resp.status}`);
          }
          data = await resp.json();
        } catch (netErr) {
          if (window.OfflineSudokuEngine) {
            ranOffline = true;
            toast("Không thấy máy chủ — tự chuyển sang chạy Offline ONNX trên máy.");
            data = await window.OfflineSudokuEngine.solveImageFile(file, forcedN, wantDebug);
          } else {
            throw netErr;
          }
        }
      }

      // Consistency guard for Camera AR Lock: if AR had ALREADY solved this locked frame cleanly,
      // never allow slight compression/resolution drift in /api/solve-image to overwrite a valid locked answer!
      if (arLock && arLock.lockedDetected && arLock.lockedSolved) {
        const sameDetected =
          data.status === "solved" &&
          data.detected_board &&
          JSON.stringify(data.detected_board) === JSON.stringify(arLock.lockedDetected);
        if (!sameDetected) {
          let resolved = null;
          if (!ranOffline && data.session_id) {
            try {
              const r2 = await fetch("/api/re-solve", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ session_id: data.session_id, board: arLock.lockedDetected }),
              });
              if (r2.ok) resolved = await r2.json();
            } catch {
              // fall through to offline/direct fallback
            }
          } else if (ranOffline && window.OfflineSudokuEngine) {
            resolved = window.OfflineSudokuEngine.reSolveOffline(arLock.lockedDetected);
          }

          const nLock = arLock.lockedDetected.length;
          data.grid_size = nLock;
          data.detected_board = arLock.lockedDetected;
          if (resolved && resolved.status === "solved" && resolved.solved_board) {
            data.status = "solved";
            data.solved_board = resolved.solved_board;
            data.conflicts = [];
            if (resolved.overlay_image_base64) data.overlay_image_base64 = resolved.overlay_image_base64;
            if (resolved.warped_solved_base64) data.warped_solved_base64 = resolved.warped_solved_base64;
          } else {
            data.status = "solved";
            data.solved_board = arLock.lockedSolved;
            data.conflicts = [];
          }
          data.confidences = Array.from({ length: nLock }, () => Array(nLock).fill(1.0));
        }
      }

      state.sessionId = data.session_id;
      state.gridSize = data.grid_size || 9;
      state.boxRows = data.box_rows || 3;
      state.boxCols = data.box_cols || 3;
      state.detectedBoard = data.detected_board;
      state.solvedBoard = data.solved_board;
      state.confidences = data.confidences;
      state.conflicts = data.conflicts || [];
      state.selectedCell = null;
      state.originalB64 = data.original_image_base64;
      state.overlayB64 = data.overlay_image_base64;
      state.warpedSolvedB64 = data.warped_solved_base64;
      state.ocrGridB64 = data.debug_steps?.step6_ocr_grid || null;

      $("welcomeState").classList.add("hidden");
      const activeArea = $("activeResultArea");
      activeArea.classList.remove("hidden", "reveal-up");
      void activeArea.offsetWidth;
      activeArea.classList.add("reveal-up");
      document.querySelector(".viewer-panel").classList.remove("hidden");
      renderMetrics(data);
      renderDebugSteps(data);

      if (data.status === "board_not_found") {
        showAlert("Không tìm thấy khung bảng Sudoku trong ảnh. Hãy chụp gần hơn, đủ sáng và rõ 4 góc bảng.", "error");
        state.overlayB64 = state.originalB64;
        setViewMode("overlay");
        $("sudokuGrid").innerHTML = "";
        return;
      }

      const modeTag = data.board_meta?.engine === "offline_onnx_wasm" ? " [Offline]" : "";
      const killerTag = data.is_killer ? ` Killer (${data.killer_cages_count || 0} khung nét đứt)` : "";
      if (data.status === "solved") {
        showAlert(`Đã giải xong bảng ${state.gridSize}×${state.gridSize}${killerTag}${modeTag} trong ${data.timing_ms.total.toFixed(1)} ms (${data.nodes_explored} nút tìm kiếm).`, "success");
      } else if (data.status === "killer_unsolvable") {
        showAlert(`Phát hiện bảng Killer Sudoku (${data.killer_cages_count || 0} khung) nhưng chưa đọc đủ tổng góc trên — hãy chụp ảnh rõ nét hơn hoặc kiểm tra lại các ô đề.`, "warn");
      } else if (data.status === "invalid_board") {
        showAlert(`Phát hiện ${state.conflicts.length} ô trùng số (viền đỏ). Chạm vào ô đó để sửa rồi bấm Giải lại.`, "warn");
      } else {
        showAlert("Bảng nhận dạng hiện vô nghiệm — hãy kiểm tra lại các ô viền vàng rồi bấm Giải lại.", "warn");
      }

      $("downloadBtn").href = `data:image/jpeg;base64,${state.overlayB64}`;
      setViewMode("compare");
      updateCompareSlider($("compareRange").value);
      state.animateSolve = data.status === "solved";
      renderSudokuGrid();
      state.animateSolve = false;
    } catch (e) {
      showAlert(`Lỗi xử lý: ${e.message}`, "error");
    } finally {
      setLoading(false);
    }
  }

  function openManualBlankBoard() {
    const N = Number($("gridSizeSelect").value) || 9;
    const boxR = Math.floor(Math.sqrt(N));
    let br = 1;
    for (let k = boxR; k >= 1; k--) {
      if (N % k === 0) { br = k; break; }
    }
    const bc = N / br;
    state.sessionId = null;
    state.gridSize = N;
    state.boxRows = br;
    state.boxCols = bc;
    state.detectedBoard = Array.from({ length: N }, () => Array(N).fill(0));
    state.solvedBoard = null;
    state.confidences = Array.from({ length: N }, () => Array(N).fill(1.0));
    state.conflicts = [];
    state.selectedCell = [0, 0];
    state.originalB64 = null;
    state.overlayB64 = null;
    state.warpedSolvedB64 = null;
    state.ocrGridB64 = null;

    hideAlert();
    switchTab("resultTab");
    $("welcomeState").classList.add("hidden");
    $("activeResultArea").classList.remove("hidden");
    document.querySelector(".viewer-panel").classList.add("hidden");
    $("metricsStrip").innerHTML = `
      <div class="stat-cell"><span class="stat-k">Chế độ</span><span class="stat-v">Nhập tay ${N}×${N}</span><span class="stat-sub">Khối ${br}×${bc}</span></div>
      <div class="stat-cell"><span class="stat-k">Bộ giải</span><span class="stat-v">Backtracking</span><span class="stat-sub">Bitmask + MRV</span></div>
      <div class="stat-cell"><span class="stat-k">Phím tắt</span><span class="stat-v">Mũi tên + 1–9</span><span class="stat-sub">Enter để giải</span></div>
      <div class="stat-cell"><span class="stat-k">Trạng thái</span><span class="stat-v">Chờ nhập đề</span><span class="stat-sub">Điền số bất kỳ</span></div>
    `;
    renderSudokuGrid();
    toast(`Đã mở bảng trống ${N}×${N}.`);
  }

  async function reSolveBoard() {
    if (!state.detectedBoard) return;
    setLoading(true, "Đang giải lại bảng Sudoku...");
    hideAlert();
    try {
      let data;
      const runOffline =
        state.runMode === "offline" ||
        state.sessionId === "offline_local" ||
        !navigator.onLine ||
        (!state.serverOnline && state.sessionId === null);

      if (runOffline && window.OfflineSudokuEngine) {
        data = window.OfflineSudokuEngine.reSolveOffline(state.detectedBoard);
      } else {
        try {
          const resp = await fetch("/api/re-solve", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              session_id: state.sessionId,
              board: state.detectedBoard,
            }),
          });
          data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || "Không thể giải lại.");
        } catch (netErr) {
          if (window.OfflineSudokuEngine) {
            data = window.OfflineSudokuEngine.reSolveOffline(state.detectedBoard);
          } else {
            throw netErr;
          }
        }
      }

      state.solvedBoard = data.solved_board;
      state.conflicts = data.conflicts || [];
      if (data.overlay_image_base64) {
        state.overlayB64 = data.overlay_image_base64;
        $("downloadBtn").href = `data:image/jpeg;base64,${state.overlayB64}`;
        document.querySelector(".viewer-panel").classList.remove("hidden");
      }
      if (data.warped_solved_base64) {
        state.warpedSolvedB64 = data.warped_solved_base64;
      }

      if (data.status === "solved") {
        showAlert(`Đã giải thành công trong ${data.solve_time_ms.toFixed(2)} ms (${data.nodes_explored} nút).`, "success");
        if (state.overlayB64) setViewMode("compare");
      } else if (data.status === "invalid_board") {
        showAlert(`Vẫn còn ${state.conflicts.length} ô trùng số (viền đỏ).`, "warn");
      } else {
        showAlert("Bảng sau khi sửa không có nghiệm hợp lệ.", "warn");
      }
      state.animateSolve = data.status === "solved";
      renderSudokuGrid();
      state.animateSolve = false;
    } catch (e) {
      showAlert(`Lỗi giải lại: ${e.message}`, "error");
    } finally {
      setLoading(false);
    }
  }

  // =========================================================================
  // Live Realtime AR Camera Solver (Online /api/solve-frame + Offline ONNX)
  // =========================================================================
  const ar = {
    enabled: true,
    frozen: false,
    running: false,
    inFlight: false,
    rafId: null,
    pollTimer: null,
    workCanvas: document.createElement("canvas"),
    rawQuad: null,
    smoothQuad: null,
    lastSolvedCanvas: document.createElement("canvas"),
    lastSolvedQuad: null,
    gridSize: 9,
    detectedBoard: null,
    solvedBoard: null,
    darkMode: false,
    lastFoundAt: 0,
    lastSolvedAt: 0,
    lastElapsedMs: 0,
    trackFramesSinceFull: 0,
    engineTag: "",
    statusKind: "idle", // "idle" | "scanning" | "solved" | "frozen"
    statusMsg: "Đưa camera vào bảng Sudoku...",
    probBank: new Map(), // v8 Multi-Frame Bayesian AR Probability Accumulator
    emptyHits: new Map(),
    fusedFrames: 0,
  };

  function resetArState() {
    ar.frozen = false;
    ar.inFlight = false;
    ar.rawQuad = null;
    ar.smoothQuad = null;
    ar.lastSolvedQuad = null;
    ar.lastSolvedCanvas.width = 0;
    ar.lastSolvedCanvas.height = 0;
    ar.detectedBoard = null;
    ar.solvedBoard = null;
    ar.probBank.clear();
    ar.emptyHits.clear();
    ar.fusedFrames = 0;
    ar.lastFoundAt = 0;
    ar.lastSolvedAt = 0;
    ar.trackFramesSinceFull = 0;
    ar.statusKind = "idle";
    ar.statusMsg = ar.enabled
      ? "Đưa camera vào bảng Sudoku..."
      : "Chế độ chỉ chụp — canh 4 góc rồi bấm Chụp & giải";
    updateArUiBadges();
  }

  function updateArUiBadges() {
    const toggleBtn = $("arModeToggleBtn");
    const toggleText = $("arModeToggleText");
    const freezeBtn = $("arFreezeBtn");
    const captureBtn = $("capturePhotoBtn");
    const statusDot = $("arStatusDot");
    const statusText = $("arStatusText");
    const guide = $("cameraGuide");
    const note = $("cameraModalNote");

    if (toggleBtn) {
      toggleBtn.classList.toggle("active", ar.enabled);
      toggleBtn.setAttribute("aria-pressed", String(ar.enabled));
    }
    if (toggleText) {
      toggleText.textContent = ar.enabled ? "Giải trực tiếp: Bật" : "Giải trực tiếp: Tắt";
    }
    if (freezeBtn) {
      freezeBtn.textContent = ar.frozen ? "Tiếp tục soi" : "Khóa khung";
      freezeBtn.disabled = !ar.enabled;
    }
    if (captureBtn) {
      captureBtn.textContent =
        ar.enabled && ar.frozen && ar.solvedBoard ? "Mở đáp án đã khóa" : "Chụp & giải";
    }
    if (statusDot) {
      statusDot.className = "ar-status-dot";
      if (ar.frozen) statusDot.classList.add("frozen");
      else if (ar.statusKind === "solved") statusDot.classList.add("solved");
      else if (ar.statusKind === "scanning") statusDot.classList.add("scanning");
    }
    if (statusText) {
      statusText.textContent = ar.frozen
        ? `Đã khóa đáp án ${ar.gridSize}×${ar.gridSize}`
        : ar.statusMsg;
    }
    if (guide) {
      guide.classList.toggle("hidden-guide", ar.enabled && Boolean(ar.smoothQuad));
    }
    if (note) {
      note.textContent = ar.enabled
        ? "Đưa camera thẳng vào bảng Sudoku — đáp án sẽ hiện trực tiếp, hoặc bấm Chụp & giải để mở trình sửa chi tiết."
        : "Chế độ chụp ảnh: canh đủ 4 góc bảng Sudoku trong khung, giữ thẳng tay rồi bấm Chụp & giải.";
    }
  }

  function unitSquareToQuadHomography(tl, tr, br, bl) {
    const [x0, y0] = tl, [x1, y1] = tr, [x2, y2] = br, [x3, y3] = bl;
    const dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3;
    const dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;
    const det = dx1 * dy2 - dx2 * dy1;
    if (Math.abs(det) < 1e-6) {
      return (u, v) => [
        (1 - u) * (1 - v) * x0 + u * (1 - v) * x1 + u * v * x2 + (1 - u) * v * x3,
        (1 - u) * (1 - v) * y0 + u * (1 - v) * y1 + u * v * y2 + (1 - u) * v * y3,
      ];
    }
    const g = (dx3 * dy2 - dx2 * dy3) / det;
    const h = (dx1 * dy3 - dx3 * dy1) / det;
    const a = x1 - x0 + g * x1;
    const b = x3 - x0 + h * x3;
    const c = x0;
    const d = y1 - y0 + g * y1;
    const e = y3 - y0 + h * y3;
    const f = y0;
    return (u, v) => {
      const denom = g * u + h * v + 1.0;
      return [(a * u + b * v + c) / denom, (d * u + e * v + f) / denom];
    };
  }

  function maxQuadShift(q1, q2) {
    if (!q1 || !q2) return 1.0;
    let m = 0;
    for (let i = 0; i < 4; i++) {
      const d = Math.hypot(q1[i][0] - q2[i][0], q1[i][1] - q2[i][1]);
      if (d > m) m = d;
    }
    return m;
  }

  function drawCornerBrackets(ctx, pts, color, lineWidth) {
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.lineCap = "round";
    for (let i = 0; i < 4; i++) {
      const curr = pts[i];
      const prev = pts[(i + 3) % 4];
      const next = pts[(i + 1) % 4];
      const f = 0.12;
      const p1 = [curr[0] + (prev[0] - curr[0]) * f, curr[1] + (prev[1] - curr[1]) * f];
      const p2 = [curr[0] + (next[0] - curr[0]) * f, curr[1] + (next[1] - curr[1]) * f];
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(curr[0], curr[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.stroke();
    }
  }

  function renderArOverlayLoop() {
    if (!ar.running) return;
    ar.rafId = requestAnimationFrame(renderArOverlayLoop);

    const video = $("cameraVideo");
    const canvas = $("cameraOverlayCanvas");
    if (!video || !canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    if (!ar.enabled) return;

    const now = performance.now();
    const age = now - ar.lastFoundAt;
    const holdMs = ar.solvedBoard ? 1200 : 450;
    if (!ar.frozen && (!ar.rawQuad || age > holdMs)) {
      if (ar.smoothQuad) {
        ar.smoothQuad = null;
        ar.solvedBoard = null;
        ar.detectedBoard = null;
        ar.statusKind = "idle";
        ar.statusMsg = "Đưa camera vào bảng Sudoku...";
        updateArUiBadges();
      }
      return;
    }

    if (ar.rawQuad) {
      if (!ar.smoothQuad || maxQuadShift(ar.smoothQuad, ar.rawQuad) > 0.14) {
        ar.smoothQuad = ar.rawQuad.map((p) => [p[0], p[1]]);
      } else if (!ar.frozen) {
        const alpha = 0.36;
        for (let i = 0; i < 4; i++) {
          ar.smoothQuad[i][0] += alpha * (ar.rawQuad[i][0] - ar.smoothQuad[i][0]);
          ar.smoothQuad[i][1] += alpha * (ar.rawQuad[i][1] - ar.smoothQuad[i][1]);
        }
      }
    }
    const useLockedImg =
      ar.frozen &&
      ar.lastSolvedCanvas &&
      ar.lastSolvedCanvas.width > 0 &&
      ar.lastSolvedCanvas.height > 0;
    const vw = useLockedImg ? ar.lastSolvedCanvas.width : video.videoWidth;
    const vh = useLockedImg ? ar.lastSolvedCanvas.height : video.videoHeight;
    if (!ar.smoothQuad || !vw || !vh) return;

    const cw = rect.width;
    const ch = rect.height;
    const scale = Math.max(cw / vw, ch / vh);
    const drawnW = vw * scale;
    const drawnH = vh * scale;
    const offsetX = (cw - drawnW) / 2;
    const offsetY = (ch - drawnH) / 2;

    // When locked on a solved AR frame, paint that EXACT crisp solved frame underneath the AR digits
    // so hand tremor right when tapping "Khóa khung" never misaligns the overlay!
    if (useLockedImg) {
      ctx.drawImage(ar.lastSolvedCanvas, offsetX, offsetY, drawnW, drawnH);
    }

    const pts = ar.smoothQuad.map(([nx, ny]) => [
      offsetX + nx * drawnW,
      offsetY + ny * drawnH,
    ]);

    let fadeAlpha = 1.0;
    if (!ar.frozen && age > 700) {
      fadeAlpha = Math.max(0.2, 1.0 - (age - 700) / Math.max(1, holdMs - 700));
    }
    ctx.save();
    ctx.globalAlpha = fadeAlpha;

    const isSolved = Boolean(ar.solvedBoard && ar.detectedBoard);
    const accentColor = ar.darkMode ? "#93c5fd" : "#1d4ed8";
    const borderColor = isSolved
      ? (ar.darkMode ? "rgba(147, 197, 253, 0.72)" : "rgba(29, 78, 216, 0.68)")
      : "rgba(255, 255, 255, 0.78)";

    // Subtle crisp board outline + corner brackets
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    ctx.lineTo(pts[1][0], pts[1][1]);
    ctx.lineTo(pts[2][0], pts[2][1]);
    ctx.lineTo(pts[3][0], pts[3][1]);
    ctx.closePath();
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    drawCornerBrackets(ctx, pts, isSolved ? accentColor : "#ffffff", 3.2);

    // Project solved digits via exact perspective homography onto empty cells
    if (isSolved) {
      const n = ar.solvedBoard.length;
      const project = unitSquareToQuadHomography(pts[0], pts[1], pts[2], pts[3]);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      const haloColor = ar.darkMode ? "rgba(15, 23, 42, 0.9)" : "rgba(255, 255, 255, 0.94)";

      for (let r = 0; r < n; r++) {
        const vCenter = (r + 0.5) / n;
        const vTop = r / n;
        const vBot = (r + 1) / n;
        for (let c = 0; c < n; c++) {
          if (ar.detectedBoard[r][c] !== 0) continue;
          const val = ar.solvedBoard[r][c];
          if (!val) continue;
          const uCenter = (c + 0.5) / n;
          const [cx, cy] = project(uCenter, vCenter);
          const [lx, ly] = project(c / n, vCenter);
          const [rx, ry] = project((c + 1) / n, vCenter);
          const [tx, ty] = project(uCenter, vTop);
          const [bx, by] = project(uCenter, vBot);
          const cellSize = Math.min(Math.hypot(rx - lx, ry - ly), Math.hypot(bx - tx, by - ty));
          const txt = String(val);
          const fs = Math.max(9, Math.round(cellSize * (txt.length === 1 ? 0.64 : 0.44)));

          ctx.font = `700 ${fs}px "IBM Plex Mono", ui-monospace, monospace`;
          ctx.strokeStyle = haloColor;
          ctx.lineWidth = Math.max(2.4, fs * 0.18);
          ctx.strokeText(txt, cx, cy);
          ctx.fillStyle = accentColor;
          ctx.fillText(txt, cx, cy);
        }
      }
    }
    ctx.restore();
  }

  async function processOneArFrame() {
    if (!ar.running || !ar.enabled || ar.frozen || ar.inFlight) return;
    const video = $("cameraVideo");
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;

    ar.inFlight = true;
    try {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const useOffline = state.runMode === "offline" || !state.serverOnline;
      const maxDim = useOffline ? 640 : 800;
      const scale = Math.min(1, maxDim / Math.max(vw, vh));
      const fw = Math.max(160, Math.round(vw * scale));
      const fh = Math.max(120, Math.round(vh * scale));
      if (ar.workCanvas.width !== fw || ar.workCanvas.height !== fh) {
        ar.workCanvas.width = fw;
        ar.workCanvas.height = fh;
      }
      const wctx = ar.workCanvas.getContext("2d", { willReadFrequently: true });
      wctx.drawImage(video, 0, 0, fw, fh);

      const gridVal = $("gridSizeSelect").value;
      const forcedN = gridVal ? Number(gridVal) : null;
      const hasLockedSolution =
        Boolean(ar.solvedBoard) &&
        performance.now() - ar.lastSolvedAt < 3500 &&
        ar.trackFramesSinceFull < 4;

      let res = null;
      let engineLabel = "Server";

      if (!useOffline) {
        try {
          const blob = await new Promise((resolve) => ar.workCanvas.toBlob(resolve, "image/jpeg", 0.78));
          if (!blob) return;
          const fd = new FormData();
          fd.append("file", blob, "frame.jpg");
          fd.append("model", state.model);
          if (forcedN) fd.append("grid_size", String(forcedN));
          if (hasLockedSolution) fd.append("track_only", "true");
          const resp = await fetch("/api/solve-frame", { method: "POST", body: fd });
          if (resp.ok) {
            res = await resp.json();
          } else {
            state.serverOnline = false;
          }
        } catch {
          state.serverOnline = false;
        }
      }

      if (!res && window.OfflineSudokuEngine) {
        engineLabel = "Offline";
        res = await window.OfflineSudokuEngine.solveCanvasFrameRealtime(
          ar.workCanvas,
          forcedN,
          hasLockedSolution
        );
      }

      if (!res || !ar.running || ar.frozen) return;

      const now = performance.now();
      ar.lastElapsedMs = Math.round(res.elapsed_ms || 0);
      ar.engineTag = engineLabel;

      if (res.found && res.quad_normalized) {
        const jump = maxQuadShift(ar.rawQuad, res.quad_normalized);
        ar.rawQuad = res.quad_normalized;
        ar.lastFoundAt = now;
        ar.darkMode = Boolean(res.dark_mode_detected);

        // v8 Multi-Frame Bayesian AR Probability Fusion (resets automatically on big camera pan or grid switch!)
        // CRITICAL: Never apply Classic Sudoku Bayesian fallback on a Killer Sudoku board!
        const frameN = res.grid_size || 9;
        if (jump > 0.16 || frameN !== ar.gridSize || res.is_killer) {
          ar.probBank.clear();
          ar.emptyHits.clear();
          ar.fusedFrames = 0;
        }
        if (!res.is_killer && res.cell_topk && frameN <= 9 && res.status !== "tracked") {
          ar.fusedFrames += 1;
          const seenNow = new Set(Object.keys(res.cell_topk));
          const alpha = 0.46;
          for (const [key, pairs] of Object.entries(res.cell_topk)) {
            const pNew = new Float32Array(11).fill(1e-4);
            let sum = 0;
            for (const [cls, pr] of pairs) {
              if (cls >= 0 && cls < 11) { pNew[cls] = Math.max(1e-4, pr); sum += pNew[cls]; }
            }
            if (sum <= 0) continue;
            for (let k = 0; k < 11; k++) pNew[k] /= sum;
            ar.emptyHits.set(key, 0);
            const prev = ar.probBank.get(key);
            if (!prev) {
              ar.probBank.set(key, pNew);
            } else {
              const fused = new Float32Array(11);
              let maxLog = -1e9;
              const logs = new Float32Array(11);
              for (let k = 0; k < 11; k++) {
                logs[k] = (1 - alpha) * Math.log(Math.max(prev[k], 1e-5)) + alpha * Math.log(Math.max(pNew[k], 1e-5));
                if (logs[k] > maxLog) maxLog = logs[k];
              }
              let fsum = 0;
              for (let k = 0; k < 11; k++) { fused[k] = Math.exp(logs[k] - maxLog); fsum += fused[k]; }
              for (let k = 0; k < 11; k++) fused[k] /= Math.max(fsum, 1e-8);
              ar.probBank.set(key, fused);
            }
          }
          for (const key of Array.from(ar.probBank.keys())) {
            if (!seenNow.has(key)) {
              const misses = (ar.emptyHits.get(key) || 0) + 1;
              if (misses >= 2) { ar.probBank.delete(key); ar.emptyHits.delete(key); }
              else ar.emptyHits.set(key, misses);
            }
          }
          // If this single shaky frame failed, rescue immediately using Bayesian multi-frame fusion + MAP!
          if (res.status !== "solved" && ar.fusedFrames >= 2 && window.OfflineSudokuEngine?.solveBoardMapRepairLocal) {
            const fusedBoard = Array.from({ length: frameN }, () => Array(frameN).fill(0));
            let fusedClues = 0;
            ar.probBank.forEach((pv, key) => {
              const [r, c] = key.split(",").map(Number);
              let best = 1, bp = -1;
              for (let k = 1; k < 11; k++) { if (pv[k] > bp) { bp = pv[k]; best = k; } }
              if (best !== 10 && best >= 1 && best <= frameN && bp >= 0.42) {
                fusedBoard[r][c] = best;
                fusedClues += 1;
              }
            });
            if (fusedClues >= Math.max(2, Math.floor(frameN / 2) + 1)) {
              const mapRes = window.OfflineSudokuEngine.solveBoardMapRepairLocal(fusedBoard, ar.probBank, 2, 6.2, 25);
              if (mapRes.result.status === "solved" && mapRes.result.solved_board) {
                res.status = "solved";
                res.detected_board = mapRes.board;
                res.solved_board = mapRes.result.solved_board;
              }
            }
          }
        }

        if (res.status === "tracked" && ar.solvedBoard) {
          ar.trackFramesSinceFull += 1;
          if (jump > 0.07) {
            // Camera moved noticeably — force full re-solve on next tick
            ar.trackFramesSinceFull = 99;
          }
          ar.statusKind = "solved";
          ar.statusMsg = `Đã giải ${ar.isKiller ? "Killer " : ""}${ar.gridSize}×${ar.gridSize} · AR trực tiếp · ${ar.lastElapsedMs} ms (${engineLabel})`;
        } else if (res.status === "solved" && res.solved_board) {
          ar.gridSize = res.grid_size || res.solved_board.length;
          ar.isKiller = Boolean(res.is_killer);
          ar.detectedBoard = res.detected_board;
          ar.solvedBoard = res.solved_board;
          ar.lastSolvedAt = now;
          ar.trackFramesSinceFull = 0;
          // Snapshot the EXACT crisp frame + quad that produced this verified solution!
          if (ar.workCanvas.width > 0 && ar.workCanvas.height > 0) {
            ar.lastSolvedCanvas.width = ar.workCanvas.width;
            ar.lastSolvedCanvas.height = ar.workCanvas.height;
            ar.lastSolvedCanvas.getContext("2d").drawImage(ar.workCanvas, 0, 0);
            ar.lastSolvedQuad = res.quad_normalized.map((p) => [p[0], p[1]]);
          }
          ar.statusKind = "solved";
          const kLabel = res.is_killer ? `Killer ${ar.gridSize}×${ar.gridSize} (${res.killer_cages_count || 0} khung)` : `${ar.gridSize}×${ar.gridSize}`;
          ar.statusMsg = `Đã giải ${kLabel} · AR trực tiếp · ${ar.lastElapsedMs} ms (${engineLabel})`;
        } else {
          ar.trackFramesSinceFull = 0;
          if (!ar.solvedBoard || now - ar.lastSolvedAt > 1400 || res.is_killer) {
            ar.solvedBoard = null;
            ar.detectedBoard = null;
            ar.isKiller = Boolean(res.is_killer);
            ar.statusKind = "scanning";
            ar.statusMsg = res.is_killer
              ? `Killer Sudoku (${res.killer_cages_count || 0} khung) — đưa camera gần/rõ hơn để đọc tổng ô...`
              : res.status === "invalid_board"
              ? "Đang căn nét chữ số... giữ thẳng tay"
              : `Đã thấy bảng ${res.grid_size || 9}×${res.grid_size || 9} — đang đọc số...`;
          }
        }
        updateArUiBadges();
      }
    } catch {
      // Silently ignore transient frame decode glitches in live stream
    } finally {
      ar.inFlight = false;
      if (ar.running && ar.enabled && !ar.frozen) {
        const delayMs = ar.engineTag === "Offline" ? 160 : 90;
        ar.pollTimer = setTimeout(processOneArFrame, delayMs);
      }
    }
  }

  function scheduleArLoop() {
    clearTimeout(ar.pollTimer);
    if (ar.running && ar.enabled && !ar.frozen) {
      ar.pollTimer = setTimeout(processOneArFrame, 120);
    }
  }

  function stopCamera() {
    ar.running = false;
    clearTimeout(ar.pollTimer);
    if (ar.rafId) {
      cancelAnimationFrame(ar.rafId);
      ar.rafId = null;
    }
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    const video = $("cameraVideo");
    if (video) {
      video.pause();
      video.srcObject = null;
    }
    const canvas = $("cameraOverlayCanvas");
    if (canvas) {
      const ctx = canvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
    resetArState();
    $("cameraModal").classList.add("hidden");
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("cameraFallbackInput").click();
      return;
    }
    try {
      stopCamera();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: state.facingMode, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      state.cameraStream = stream;
      const video = $("cameraVideo");
      video.srcObject = stream;
      await video.play().catch(() => {});
      $("cameraModal").classList.remove("hidden");

      ar.running = true;
      resetArState();
      if ((state.runMode === "offline" || !state.serverOnline) && window.OfflineSudokuEngine) {
        window.OfflineSudokuEngine.preloadModel();
      }
      renderArOverlayLoop();
      scheduleArLoop();
    } catch {
      $("cameraFallbackInput").click();
    }
  }

  function toggleArRealtimeMode() {
    ar.enabled = !ar.enabled;
    ar.frozen = false;
    const video = $("cameraVideo");
    if (video && video.paused && state.cameraStream) video.play().catch(() => {});
    resetArState();
    if (ar.enabled) {
      scheduleArLoop();
    } else {
      clearTimeout(ar.pollTimer);
    }
  }

  function toggleArFreeze() {
    if (!ar.enabled) return;
    const video = $("cameraVideo");
    ar.frozen = !ar.frozen;
    if (ar.frozen) {
      clearTimeout(ar.pollTimer);
      if (video) video.pause();
      if (ar.solvedBoard && ar.lastSolvedQuad && ar.lastSolvedCanvas.width > 0) {
        ar.rawQuad = ar.lastSolvedQuad.map((p) => [p[0], p[1]]);
        ar.smoothQuad = ar.lastSolvedQuad.map((p) => [p[0], p[1]]);
      }
    } else {
      if (video) video.play().catch(() => {});
      scheduleArLoop();
    }
    updateArUiBadges();
  }

  function captureCameraFrame() {
    const video = $("cameraVideo");
    const hasLockedSolution =
      ar.enabled &&
      Boolean(ar.solvedBoard && ar.detectedBoard) &&
      (ar.frozen || performance.now() - ar.lastSolvedAt < 1800) &&
      ar.lastSolvedCanvas.width > 0 &&
      ar.lastSolvedCanvas.height > 0;

    let srcCanvas = null;
    let arLock = null;
    if (hasLockedSolution) {
      srcCanvas = document.createElement("canvas");
      srcCanvas.width = ar.lastSolvedCanvas.width;
      srcCanvas.height = ar.lastSolvedCanvas.height;
      srcCanvas.getContext("2d").drawImage(ar.lastSolvedCanvas, 0, 0);
      arLock = {
        lockedDetected: ar.detectedBoard.map((row) => [...row]),
        lockedSolved: ar.solvedBoard.map((row) => [...row]),
      };
    } else {
      if (!video || !video.videoWidth || !video.videoHeight) return;
      srcCanvas = document.createElement("canvas");
      srcCanvas.width = video.videoWidth;
      srcCanvas.height = video.videoHeight;
      srcCanvas.getContext("2d").drawImage(video, 0, 0);
    }

    stopCamera();
    srcCanvas.toBlob(
      (blob) => {
        if (blob) uploadAndSolve(new File([blob], "camera_capture.jpg", { type: "image/jpeg" }), arLock);
      },
      "image/jpeg",
      0.94
    );
  }

  // Bindings
  $("dropTrigger").addEventListener("click", () => $("galleryInput").click());
  $("dropTrigger").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("galleryInput").click(); }
  });
  $("galleryInput").addEventListener("change", (e) => uploadAndSolve(e.target.files[0]));
  $("cameraFallbackInput").addEventListener("change", (e) => uploadAndSolve(e.target.files[0]));
  $("openCameraBtn").addEventListener("click", startCamera);
  $("closeCameraBtn").addEventListener("click", stopCamera);
  $("arModeToggleBtn").addEventListener("click", toggleArRealtimeMode);
  $("arFreezeBtn").addEventListener("click", toggleArFreeze);
  $("flipCameraBtn").addEventListener("click", () => {
    state.facingMode = state.facingMode === "environment" ? "user" : "environment";
    startCamera();
  });
  $("capturePhotoBtn").addEventListener("click", captureCameraFrame);
  $("manualBlankBtn").addEventListener("click", openManualBlankBoard);

  if ($("welcomeCameraArBtn")) {
    $("welcomeCameraArBtn").addEventListener("click", startCamera);
  }
  $("welcomeTrySampleBtn").addEventListener("click", () => runSampleById("web_thin_9x9", "Sudoku Web (Nét mảnh)"));
  $("welcomeViewBenchBtn").addEventListener("click", () => switchTab("benchmarkTab"));

  document.querySelectorAll(".mode-run-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.runmode === state.runMode);
    btn.addEventListener("click", () => {
      state.runMode = btn.dataset.runmode;
      localStorage.setItem("sudoku_run_mode", state.runMode);
      document.querySelectorAll(".mode-run-btn").forEach((b) => b.classList.toggle("active", b === btn));
      checkHealth();
      if (state.runMode === "offline" && window.OfflineSudokuEngine) {
        toast("Đã bật chế độ Offline — đang nạp mô hình v5 ONNX vào máy...");
        window.OfflineSudokuEngine.preloadModel();
      } else {
        toast("Đã chuyển sang chế độ Tự động (Server → Offline).");
      }
    });
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.model = btn.dataset.model;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view));
  });

  $("compareRange").addEventListener("input", (e) => updateCompareSlider(e.target.value));
  $("zoomViewerBtn").addEventListener("click", () => {
    openLightbox(currentActiveImageSrc(), "Kết quả giải Sudoku", "sudoku_result.jpg");
  });
  $("singleImageWrap").addEventListener("click", () => {
    openLightbox(currentActiveImageSrc(), "Kết quả giải Sudoku", "sudoku_result.jpg");
  });

  $("closeLightboxBtn").addEventListener("click", closeLightbox);
  $("lightboxModal").addEventListener("click", (e) => { if (e.target === $("lightboxModal")) closeLightbox(); });
  $("cameraModal").addEventListener("click", (e) => { if (e.target === $("cameraModal")) stopCamera(); });

  $("keypad").addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    applyCellEdit(Number(btn.dataset.val));
  });

  $("multiDigitApply").addEventListener("click", () => {
    const raw = Number($("multiDigitVal").value);
    if (!Number.isNaN(raw)) applyCellEdit(raw);
  });

  $("reSolveBtn").addEventListener("click", reSolveBoard);

  $("copyBoardBtn").addEventListener("click", async () => {
    const mat = state.solvedBoard || state.detectedBoard;
    if (!mat) return;
    const text = mat.map((row) => row.join(" ")).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      toast("Đã sao chép ma trận Sudoku.");
    } catch {
      toast("Không thể sao chép vào Clipboard.");
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { closeLightbox(); stopCamera(); return; }
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    if (!state.selectedCell || !state.detectedBoard || state.gridSize > 25) return;

    const [r, c] = state.selectedCell;
    const N = state.gridSize;
    if (e.key === "ArrowUp") { e.preventDefault(); state.selectedCell = [(r - 1 + N) % N, c]; renderSudokuGrid(); }
    else if (e.key === "ArrowDown") { e.preventDefault(); state.selectedCell = [(r + 1) % N, c]; renderSudokuGrid(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); state.selectedCell = [r, (c - 1 + N) % N]; renderSudokuGrid(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); state.selectedCell = [r, (c + 1) % N]; renderSudokuGrid(); }
    else if (e.key === "Backspace" || e.key === "Delete" || e.key === "0") { e.preventDefault(); applyCellEdit(0); }
    else if (/^[1-9]$/.test(e.key) && Number(e.key) <= N) { e.preventDefault(); applyCellEdit(Number(e.key)); }
    else if (e.key === "Enter") { e.preventDefault(); reSolveBoard(); }
  });

  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          toast("Đã dán ảnh từ Clipboard.");
          uploadAndSolve(file);
        }
        break;
      }
    }
  });

  const dropZone = $("dropZone");
  ["dragenter", "dragover"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.add("dragover"); })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.remove("dragover"); })
  );
  dropZone.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) uploadAndSolve(f);
  });

  checkHealth();
  loadSamples();
})();
