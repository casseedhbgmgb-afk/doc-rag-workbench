const state = {
  mode: "search", // "search" | "ask"
  selectedDocId: null,
  selectedDocName: "全部文档",
  documents: [],
  pollingIds: new Set(),
};

const els = {
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  uploadToast: document.getElementById("upload-toast"),
  refreshDocsBtn: document.getElementById("refresh-docs-btn"),
  scopeAllBtn: document.getElementById("scope-all-btn"),
  totalDocsBadge: document.getElementById("total-docs-badge"),
  docList: document.getElementById("doc-list"),
  tabSearch: document.getElementById("tab-search"),
  tabAsk: document.getElementById("tab-ask"),
  currentScopeLabel: document.getElementById("current-scope-label"),
  topkSelect: document.getElementById("topk-select"),
  resultsPanel: document.getElementById("results-panel"),
  queryForm: document.getElementById("query-form"),
  queryInput: document.getElementById("query-input"),
  submitBtn: document.getElementById("submit-btn"),
  submitBtnText: document.getElementById("submit-btn-text"),
};

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatAnswerWithCitations(answer) {
  return escapeHtml(answer).replace(/\[(\d+)\]/g, '<span class="cite-inline">[$1]</span>');
}

function showUploadToast(message, isError = false) {
  els.uploadToast.textContent = message;
  els.uploadToast.classList.toggle("error", isError);
  els.uploadToast.classList.remove("hidden");
  clearTimeout(showUploadToast._timer);
  showUploadToast._timer = setTimeout(() => {
    els.uploadToast.classList.add("hidden");
  }, 4000);
}

function setMode(mode) {
  state.mode = mode;
  els.tabSearch.classList.toggle("active", mode === "search");
  els.tabAsk.classList.toggle("active", mode === "ask");
  els.submitBtnText.textContent = mode === "search" ? "检索" : "提问";
  els.queryInput.placeholder =
    mode === "search"
      ? "输入你想检索的关键词或问题（Enter 发送，Shift+Enter 换行）..."
      : "向文档库提问，大模型将基于召回片段生成带引用回答...";
}

function selectScope(docId, docName) {
  state.selectedDocId = docId;
  state.selectedDocName = docName;
  els.currentScopeLabel.textContent = docName;
  els.scopeAllBtn.classList.toggle("active", docId === null);
  renderDocList();
}

function statusLabel(status) {
  const map = {
    pending: "排队中",
    processing: "解析向量化中...",
    completed: "已完成",
    failed: "失败",
  };
  return map[status] || status;
}

function renderDocList() {
  const completedCount = state.documents.filter((d) => d.status === "completed").length;
  els.totalDocsBadge.textContent = `${completedCount} / ${state.documents.length} 篇`;

  if (!state.documents.length) {
    els.docList.innerHTML = '<div class="empty-hint">暂无文档，点击上方上传 PDF / TXT / MD</div>';
    return;
  }

  els.docList.innerHTML = state.documents
    .map((doc) => {
      const activeClass = state.selectedDocId === doc.id ? "active" : "";
      const pages = doc.page_count != null ? `${doc.page_count} 页` : "-";
      const chunks = `${doc.chunk_count} 块`;
      const errTitle = doc.error_message ? ` title="${escapeHtml(doc.error_message)}"` : "";
      return `
        <div class="doc-item ${activeClass}" data-doc-id="${doc.id}" data-doc-name="${escapeHtml(doc.filename)}"${errTitle}>
          <div class="doc-item-main">
            <span class="doc-name">${escapeHtml(doc.filename)}</span>
            <button class="delete-btn" data-delete-id="${doc.id}" title="删除文档">✕</button>
          </div>
          <div class="doc-meta-row">
            <span class="status-badge status-${escapeHtml(doc.status)}">${statusLabel(doc.status)}</span>
            <span>${pages} · ${chunks}</span>
          </div>
        </div>
      `;
    })
    .join("");
}

async function fetchDocuments() {
  try {
    const res = await fetch("/api/documents?limit=50");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.documents = await res.json();
    renderDocList();

    for (const doc of state.documents) {
      if ((doc.status === "pending" || doc.status === "processing") && !state.pollingIds.has(doc.id)) {
        pollDocumentStatus(doc.id);
      }
    }
  } catch (err) {
    els.docList.innerHTML = `<div class="empty-hint">加载失败：${escapeHtml(err.message)}</div>`;
  }
}

async function pollDocumentStatus(docId) {
  if (state.pollingIds.has(docId)) return;
  state.pollingIds.add(docId);

  const poll = async () => {
    try {
      const res = await fetch(`/api/documents/${docId}`);
      if (!res.ok) {
        state.pollingIds.delete(docId);
        return;
      }
      const updated = await res.json();
      const idx = state.documents.findIndex((d) => d.id === docId);
      if (idx >= 0) {
        state.documents[idx] = updated;
      } else {
        state.documents.unshift(updated);
      }
      renderDocList();

      if (updated.status === "pending" || updated.status === "processing") {
        setTimeout(poll, 2000);
      } else {
        state.pollingIds.delete(docId);
        if (updated.status === "completed") {
          showUploadToast(`《${updated.filename}》入库完成（共 ${updated.chunk_count} 个分块）`);
        } else if (updated.status === "failed") {
          showUploadToast(`《${updated.filename}》处理失败：${updated.error_message || "未知错误"}`, true);
        }
      }
    } catch {
      state.pollingIds.delete(docId);
    }
  };

  setTimeout(poll, 1500);
}

async function uploadFile(file) {
  if (!file) return;
  const formData = new FormData();
  formData.append("file", file);
  showUploadToast(`正在上传《${file.name}》...`);

  try {
    const res = await fetch("/api/documents/upload", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `上传失败 (${res.status})`);
    }
    showUploadToast(`已提交后台解析：《${data.filename}》`);
    state.documents = [data, ...state.documents.filter((d) => d.id !== data.id)];
    renderDocList();
    pollDocumentStatus(data.id);
  } catch (err) {
    showUploadToast(err.message, true);
  } finally {
    els.fileInput.value = "";
  }
}

async function deleteDocument(docId) {
  const target = state.documents.find((d) => d.id === docId);
  if (!target) return;
  if (!confirm(`确定要删除《${target.filename}》及其所有向量分块吗？`)) return;

  try {
    const res = await fetch(`/api/documents/${docId}`, { method: "DELETE" });
    if (!res.ok && res.status !== 204) {
      throw new Error(`删除失败 (${res.status})`);
    }
    state.documents = state.documents.filter((d) => d.id !== docId);
    if (state.selectedDocId === docId) {
      selectScope(null, "全部文档");
    } else {
      renderDocList();
    }
    showUploadToast(`已删除《${target.filename}》`);
  } catch (err) {
    showUploadToast(err.message, true);
  }
}

function renderCitationsHtml(citations) {
  if (!citations || !citations.length) {
    return '<div class="empty-hint">未检索到匹配的相关分块（请先上传并等待文档处理完成）。</div>';
  }
  return `
    <div class="citation-list">
      ${citations
        .map((c) => {
          const pct = (c.score * 100).toFixed(1);
          const page = c.page_number != null ? `第 ${c.page_number} 页` : "未知页码";
          return `
            <div class="citation-card">
              <div class="citation-meta">
                <div class="citation-left">
                  <span class="ref-badge">[${c.ref_index}]</span>
                  <span class="citation-file">${escapeHtml(c.filename)}</span>
                  <span class="page-tag">${page} · 分块 #${c.chunk_index}</span>
                </div>
                <span class="score-tag">相似度 ${pct}%</span>
              </div>
              <div class="citation-content">${escapeHtml(c.content)}</div>
            </div>
          `;
        })
        .join("")}
    </div>
  `;
}

function clearWelcomeIfPresent() {
  const welcome = els.resultsPanel.querySelector(".welcome-card");
  if (welcome) welcome.remove();
}

async function runQuery(text) {
  const cleaned = text.trim();
  if (!cleaned) return;

  clearWelcomeIfPresent();

  const turn = document.createElement("div");
  turn.className = "turn-card";
  turn.innerHTML = `
    <div class="user-bubble">${escapeHtml(cleaned)}</div>
    <div class="result-box">
      <div class="result-header">
        <span>${state.mode === "search" ? "正在执行向量语义检索..." : "正在检索文档并生成回答..."}</span>
        <span>范围：${escapeHtml(state.selectedDocName)}</span>
      </div>
    </div>
  `;
  els.resultsPanel.appendChild(turn);
  els.resultsPanel.scrollTop = els.resultsPanel.scrollHeight;

  els.submitBtn.disabled = true;
  const topK = Number(els.topkSelect.value) || 5;

  try {
    const endpoint = state.mode === "search" ? "/api/rag/search" : "/api/rag/ask";
    const body =
      state.mode === "search"
        ? { query: cleaned, top_k: topK, document_id: state.selectedDocId }
        : { question: cleaned, top_k: topK, document_id: state.selectedDocId };

    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || `请求失败 (HTTP ${res.status})`);
    }

    const box = turn.querySelector(".result-box");
    if (state.mode === "search") {
      box.innerHTML = `
        <div class="result-header">
          <span>向量检索命中 <strong>${data.total}</strong> 条相关分块</span>
          <span>范围：${escapeHtml(state.selectedDocName)} · Top-${topK}</span>
        </div>
        ${renderCitationsHtml(data.results)}
      `;
    } else {
      box.innerHTML = `
        <div class="result-header">
          <span>AI 问答结果 · 模型：<code>${escapeHtml(data.model)}</code></span>
          <span>引用 ${data.citations.length} 个分块</span>
        </div>
        <div class="answer-text">${formatAnswerWithCitations(data.answer)}</div>
        <div class="citations-title">参考原文证据</div>
        ${renderCitationsHtml(data.citations)}
      `;
    }
  } catch (err) {
    const box = turn.querySelector(".result-box");
    box.outerHTML = `<div class="error-box"><strong>请求未完成：</strong>${escapeHtml(err.message)}</div>`;
  } finally {
    els.submitBtn.disabled = false;
    els.resultsPanel.scrollTop = els.resultsPanel.scrollHeight;
  }
}

// 事件绑定
els.tabSearch.addEventListener("click", () => setMode("search"));
els.tabAsk.addEventListener("click", () => setMode("ask"));
els.refreshDocsBtn.addEventListener("click", fetchDocuments);
els.scopeAllBtn.addEventListener("click", () => selectScope(null, "全部文档"));

els.docList.addEventListener("click", (e) => {
  const delBtn = e.target.closest("[data-delete-id]");
  if (delBtn) {
    e.stopPropagation();
    deleteDocument(Number(delBtn.dataset.deleteId));
    return;
  }
  const item = e.target.closest(".doc-item[data-doc-id]");
  if (item) {
    selectScope(Number(item.dataset.docId), item.dataset.docName);
  }
});

els.dropzone.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) uploadFile(e.target.files[0]);
});
els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("dragover");
});
els.dropzone.addEventListener("dragleave", () => {
  els.dropzone.classList.remove("dragover");
});
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("dragover");
  if (e.dataTransfer.files?.[0]) uploadFile(e.dataTransfer.files[0]);
});

els.resultsPanel.addEventListener("click", (e) => {
  const chip = e.target.closest(".sample-chip");
  if (chip) {
    els.queryInput.value = chip.dataset.q || "";
    runQuery(els.queryInput.value);
    els.queryInput.value = "";
  }
});

els.queryForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const val = els.queryInput.value;
  els.queryInput.value = "";
  runQuery(val);
});

els.queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    els.queryForm.requestSubmit();
  }
});

// 初始化
setMode("search");
fetchDocuments();
