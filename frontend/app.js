const state = {
  mang: "all",
  forms: [],
  adminToken: "",
};

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Domain pills
document.querySelectorAll(".pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    state.mang = pill.dataset.mang;
  });
});

// Quick prompts
document.querySelectorAll(".prompt-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const input = document.getElementById("chat-input");
    input.value = chip.dataset.q;
    document.getElementById("chat-form").requestSubmit();
  });
});

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatText(str) {
  return escapeHtml(str)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(https?:\/\/[^\s<]+)/g, '<a href="$1" target="_blank" rel="noopener">$1</a>')
    .replace(/\n/g, "<br/>");
}

function appendMessage(role, htmlContent, extraHtml = "") {
  const box = document.getElementById("chat-messages");
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role}`;
  wrapper.innerHTML = `<div class="msg-bubble">${htmlContent}${extraHtml}</div>`;
  box.appendChild(wrapper);
  box.scrollTop = box.scrollHeight;
}

document.getElementById("chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("chat-input");
  const sendBtn = document.getElementById("chat-send");
  const question = input.value.trim();
  if (!question) return;

  appendMessage("user", escapeHtml(question));
  input.value = "";
  sendBtn.disabled = true;
  sendBtn.textContent = "Đang tìm...";

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mang: state.mang, top_k: 3 }),
    });
    const data = await resp.json();

    let extra = `<div class="msg-meta">`;
    extra += `<span class="badge ${data.refused ? "badge-warn" : "badge-ok"}">${
      data.refused ? "Từ chối / Cảnh báo" : "Có căn cứ"
    }</span>`;
    extra += `<span>Thời gian: ${data.latency_ms} ms</span>`;
    extra += `<span>Chế độ: ${escapeHtml(data.mode)}</span>`;
    extra += `</div>`;

    if (data.forms && data.forms.length) {
      extra += `<div class="forms-box">`;
      data.forms.forEach((f) => {
        extra += `
          <div class="mini-form-card">
            <strong>${escapeHtml(f.id)} — ${escapeHtml(f.ten_bieu_mau)}</strong><br/>
            <span>Đơn vị tiếp nhận: ${escapeHtml(f.don_vi_tiep_nhan)}</span><br/>
            ${
              f.url_tai
                ? `<a href="${escapeHtml(f.url_tai)}" target="_blank" rel="noopener">Tải biểu mẫu chính thức ICTU ↗</a>`
                : `<span class="muted">Chưa có URL tải</span>`
            }
          </div>`;
      });
      extra += `</div>`;
    }

    if (data.citations && data.citations.length) {
      extra += `<div class="citations-box">`;
      data.citations.forEach((c) => {
        extra += `
          <div class="cite-card">
            <strong>[${escapeHtml(c.doc_id)}] ${escapeHtml(c.ten_tai_lieu)}</strong>
            <span class="badge badge-info">Trang ${c.page_start}</span>
            <p class="cite-snippet">${escapeHtml(c.snippet)}</p>
          </div>`;
      });
      extra += `</div>`;
    }

    appendMessage("bot", formatText(data.answer), extra);
  } catch (err) {
    appendMessage("bot", `Lỗi kết nối API: ${escapeHtml(err.message)}`);
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Gửi câu hỏi";
  }
});

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const h = await res.json();
    document.getElementById("health-pill").textContent =
      `Sẵn sàng • ${h.total_docs} văn bản • ${h.total_chunks} đoạn • ${h.total_forms} biểu mẫu`;
  } catch {
    document.getElementById("health-pill").textContent = "Mất kết nối API";
  }
}

async function loadForms() {
  const q = document.getElementById("forms-search").value.trim();
  const nhom = document.getElementById("forms-group").value;
  const res = await fetch(`/api/forms?q=${encodeURIComponent(q)}&nhom=${encodeURIComponent(nhom)}`);
  const data = await res.json();
  state.forms = data.items || [];

  const grid = document.getElementById("forms-grid");
  grid.innerHTML = state.forms
    .map(
      (f) => `
      <div class="card form-card">
        <div>
          <span class="badge badge-info">${escapeHtml(f.id)}</span>
          <span class="badge ${f.http_status === 200 ? "badge-ok" : "badge-warn"}">
            ${f.http_status === 200 ? "HTTP 200 • Link sống" : "Chưa xác minh"}
          </span>
          <h4>${escapeHtml(f.ten_bieu_mau)}</h4>
          <p class="muted">${escapeHtml(f.mo_ta_muc_dich)}</p>
        </div>
        <div class="form-card-footer">
          <span class="muted">Nộp: ${escapeHtml(f.don_vi_tiep_nhan)}</span>
          ${
            f.url_tai
              ? `<a class="btn-primary" href="${escapeHtml(f.url_tai)}" target="_blank" rel="noopener">Tải biểu mẫu ↗</a>`
              : `<span class="muted">Chưa có link</span>`
          }
        </div>
      </div>`
    )
    .join("");

  // Populate admin selector if unlocked
  const sel = document.getElementById("edit-bm-id");
  if (sel && state.forms.length) {
    sel.innerHTML = state.forms
      .map((f) => `<option value="${escapeHtml(f.id)}">${escapeHtml(f.id)} - ${escapeHtml(f.ten_bieu_mau)}</option>`)
      .join("");
  }
}

async function loadExperiments() {
  const res = await fetch("/api/experiments");
  const data = await res.json();
  const tbody = document.querySelector("#exp-table tbody");
  tbody.innerHTML = (data.items || [])
    .map(
      (r) => `
      <tr class="${r.config === "bge-m3" ? "best-row" : ""}">
        <td>${escapeHtml(r.config)}</td>
        <td>${r.recall_at_3}</td>
        <td>${r.mrr}</td>
        <td>${r.citation_accuracy}</td>
        <td>${r.form_accuracy}</td>
        <td>${r.live_link_rate}</td>
        <td>${r.context_adherence}</td>
        <td>${r.avg_latency_sec}</td>
      </tr>`
    )
    .join("");
}

document.getElementById("forms-search").addEventListener("input", loadForms);
document.getElementById("forms-group").addEventListener("change", loadForms);

// Admin authentication & actions
document.getElementById("admin-login-btn").addEventListener("click", async () => {
  const token = document.getElementById("admin-token").value.trim();
  const statusEl = document.getElementById("admin-auth-status");
  const res = await fetch("/api/admin/verify", {
    method: "POST",
    headers: { "X-Admin-Token": token },
  });
  if (res.ok) {
    state.adminToken = token;
    statusEl.textContent = "Đã mở khóa quản trị";
    statusEl.style.color = "#136f36";
    document.getElementById("admin-workspace").classList.remove("hidden");
  } else {
    statusEl.textContent = "Sai mã xác thực!";
    statusEl.style.color = "#b91c1c";
  }
});

document.getElementById("check-links-btn").addEventListener("click", async () => {
  const out = document.getElementById("check-links-result");
  out.classList.remove("hidden");
  out.textContent = "Đang kiểm tra HTTP status toàn bộ 33 link...";
  const res = await fetch("/api/admin/forms/check-links", {
    method: "POST",
    headers: { "X-Admin-Token": state.adminToken },
  });
  const data = await res.json();
  out.textContent = `Hoàn tất: ${data.http_200}/${data.checked} link trả về HTTP 200.`;
  loadForms();
});

document.getElementById("update-form-link").addEventListener("submit", async (e) => {
  e.preventDefault();
  const bmId = document.getElementById("edit-bm-id").value;
  const urlTai = document.getElementById("edit-bm-url").value.trim();
  const msg = document.getElementById("update-form-msg");
  msg.classList.remove("hidden");
  msg.textContent = "Đang cập nhật & kiểm tra link...";
  const res = await fetch(`/api/admin/forms/${encodeURIComponent(bmId)}`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      "X-Admin-Token": state.adminToken,
    },
    body: JSON.stringify({ url_tai: urlTai }),
  });
  const data = await res.json();
  if (res.ok) {
    msg.textContent = `Đã cập nhật ${bmId} (HTTP ${data.updated.http_status}).`;
    loadForms();
  } else {
    msg.textContent = `Lỗi: ${data.detail || "Không cập nhật được"}`;
  }
});

document.getElementById("upload-doc-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = document.getElementById("upload-doc-msg");
  msg.classList.remove("hidden");
  msg.textContent = "Đang kiểm tra SHA-256, trích xuất và chunking...";

  const fd = new FormData();
  fd.append("mang", document.getElementById("upload-mang").value);
  fd.append("hieu_luc", document.getElementById("upload-hieu-luc").value);
  fd.append("ten_tai_lieu", document.getElementById("upload-title").value.trim());
  fd.append("url_nguon", document.getElementById("upload-url").value.trim());
  fd.append("file", document.getElementById("upload-file").files[0]);

  const res = await fetch("/api/admin/documents/upload", {
    method: "POST",
    headers: { "X-Admin-Token": state.adminToken },
    body: fd,
  });
  const data = await res.json();
  if (res.ok) {
    msg.textContent = `Đã thêm ${data.document.id} (+${data.added_chunks} chunks). Tổng kho: ${data.index_stats.total_docs} tài liệu.`;
    loadHealth();
  } else {
    msg.textContent = `Từ chối: ${data.detail || "Lỗi tải lên"}`;
  }
});

loadHealth();
loadForms();
loadExperiments();
