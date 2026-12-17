/**
 * admin.js - Frontend logic for CampusAI Admin Dashboard, Manage FAQs, and Chat Logs
 */

(() => {
  "use strict";

  const page = document.body.getAttribute("data-admin-page");
  const toastEl = document.getElementById("toast");
  const logoutBtn = document.getElementById("adminLogoutBtn");
  const themeBtn = document.getElementById("adminThemeBtn");
  const refreshBtn = document.getElementById("refreshEmbeddingsBtn");

  let toastTimer = null;
  let charts = {};

  function refreshIcons() {
    if (window.lucide) window.lucide.createIcons();
  }

  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 2800);
  }

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    localStorage.setItem("campusai_theme", resolved);
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    if (res.status === 401) {
      window.location.href = "/admin/login";
      throw new Error("Session expired");
    }
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Request failed");
    }
    return data;
  }

  // ------------------------------------------------------------------
  // Shared Admin Topbar / Sidebar Actions
  // ------------------------------------------------------------------

  if (logoutBtn) {
    logoutBtn.addEventListener("click", async () => {
      await fetch("/api/admin/logout", { method: "POST" });
      window.location.href = "/admin/login";
    });
  }

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const curr = document.documentElement.getAttribute("data-theme");
      applyTheme(curr === "dark" ? "light" : "dark");
    });
  }

  if (refreshBtn) {
    refreshBtn.addEventListener("click", async () => {
      refreshBtn.disabled = true;
      showToast("Refreshing AI embeddings...");
      try {
        const data = await apiFetch("/api/admin/refresh-embeddings", {
          method: "POST",
        });
        showToast(data.message);
      } catch (err) {
        showToast(err.message);
      } finally {
        refreshBtn.disabled = false;
      }
    });
  }

  // ------------------------------------------------------------------
  // Dashboard Page
  // ------------------------------------------------------------------

  function destroyChart(key) {
    if (charts[key]) {
      charts[key].destroy();
      delete charts[key];
    }
  }

  async function initDashboard() {
    try {
      const data = await apiFetch("/api/admin/analytics");
      const s = data.summary;
      const c = data.charts;

      document.getElementById("kpiConversations").textContent = s.total_conversations;
      document.getElementById("kpiQuestions").textContent = s.total_questions;
      document.getElementById("kpiMatched").textContent = s.matched_questions;
      document.getElementById("kpiUnanswered").textContent = s.unanswered_questions;
      document.getElementById(
        "kpiPendingReview"
      ).textContent = `Pending review: ${s.pending_unanswered_review}`;
      document.getElementById("kpiSimilarity").textContent = s.avg_similarity_score.toFixed(3);
      document.getElementById("kpiResponseTime").textContent = `${(
        s.avg_response_time * 1000
      ).toFixed(0)} ms`;
      document.getElementById("kpiFeedback").textContent = `${s.positive_feedback} / ${s.negative_feedback}`;
      document.getElementById("kpiFeedbackDetail").textContent = `${s.positive_feedback} positive, ${s.negative_feedback} negative`;

      renderDashboardCharts(c);
    } catch (err) {
      showToast("Failed to load analytics: " + err.message);
    }
  }

  function renderDashboardCharts(c) {
    if (!window.Chart) return;

    // 1. Daily usage
    destroyChart("daily");
    const dailyLabels = c.daily_usage.length
      ? c.daily_usage.map((d) => d.day)
      : ["No Data"];
    const dailyCounts = c.daily_usage.length
      ? c.daily_usage.map((d) => d.count)
      : [0];
    charts.daily = new Chart(document.getElementById("dailyUsageChart"), {
      type: "line",
      data: {
        labels: dailyLabels,
        datasets: [
          {
            label: "Questions Asked",
            data: dailyCounts,
            borderColor: "#2563eb",
            backgroundColor: "rgba(37, 99, 235, 0.12)",
            fill: true,
            tension: 0.25,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { beginAtZero: true, ticks: { precision: 0 } } },
      },
    });

    // 2. Most frequently asked FAQs
    destroyChart("topFaqs");
    const topLabels = c.top_faqs.length
      ? c.top_faqs.map((f) =>
          f.question.length > 36 ? f.question.slice(0, 36) + "..." : f.question
        )
      : ["No queries yet"];
    const topValues = c.top_faqs.length ? c.top_faqs.map((f) => f.hit_count) : [0];
    charts.topFaqs = new Chart(document.getElementById("topFaqsChart"), {
      type: "bar",
      data: {
        labels: topLabels,
        datasets: [
          {
            label: "Matches",
            data: topValues,
            backgroundColor: "#2563eb",
            borderRadius: 6,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: { x: { beginAtZero: true, ticks: { precision: 0 } } },
      },
    });

    // 3. Category distribution
    destroyChart("categories");
    const catLabels = c.category_distribution.length
      ? c.category_distribution.map((x) => x.category)
      : ["No Data"];
    const catValues = c.category_distribution.length
      ? c.category_distribution.map((x) => x.count)
      : [0];
    charts.categories = new Chart(document.getElementById("categoryChart"), {
      type: "bar",
      data: {
        labels: catLabels,
        datasets: [
          {
            label: "Queries",
            data: catValues,
            backgroundColor: "#3b82f6",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { beginAtZero: true, ticks: { precision: 0 } } },
      },
    });

    // 4. Answered vs Unanswered
    destroyChart("answered");
    charts.answered = new Chart(document.getElementById("answeredChart"), {
      type: "doughnut",
      data: {
        labels: ["Answered", "Unanswered / Clarification"],
        datasets: [
          {
            data: [
              c.answered_vs_unanswered.answered,
              c.answered_vs_unanswered.unanswered,
            ],
            backgroundColor: ["#2563eb", "#d97706"],
          },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false },
    });

    // 5. User satisfaction
    destroyChart("satisfaction");
    charts.satisfaction = new Chart(document.getElementById("satisfactionChart"), {
      type: "doughnut",
      data: {
        labels: ["Positive (Thumbs Up)", "Negative (Thumbs Down)"],
        datasets: [
          {
            data: [c.user_satisfaction.positive, c.user_satisfaction.negative],
            backgroundColor: ["#16a34a", "#dc2626"],
          },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false },
    });
  }

  // ------------------------------------------------------------------
  // Manage FAQs Page
  // ------------------------------------------------------------------

  function initManageFaqs() {
    const tableBody = document.getElementById("faqsTableBody");
    const countLabel = document.getElementById("faqCountLabel");
    const searchInput = document.getElementById("faqSearchInput");
    const categoryFilter = document.getElementById("faqCategoryFilter");
    const addFaqBtn = document.getElementById("addFaqBtn");

    const faqModal = document.getElementById("faqModal");
    const faqModalTitle = document.getElementById("faqModalTitle");
    const faqForm = document.getElementById("faqForm");
    const faqEditId = document.getElementById("faqEditId");
    const closeFaqModalBtn = document.getElementById("closeFaqModalBtn");
    const cancelFaqModalBtn = document.getElementById("cancelFaqModalBtn");

    const deleteModal = document.getElementById("deleteConfirmModal");
    const deleteConfirmText = document.getElementById("deleteConfirmText");
    const confirmDeleteBtn = document.getElementById("confirmDeleteBtn");
    const cancelDeleteBtn = document.getElementById("cancelDeleteBtn");
    const closeDeleteModalBtn = document.getElementById("closeDeleteModalBtn");

    let currentFaqs = [];
    let pendingDeleteId = null;
    let searchTimer = null;

    async function loadFaqs() {
      const q = encodeURIComponent(searchInput.value.trim());
      const cat = encodeURIComponent(categoryFilter.value);
      try {
        const data = await apiFetch(`/api/admin/faqs?q=${q}&category=${cat}`);
        currentFaqs = data.faqs || [];
        countLabel.textContent = currentFaqs.length;
        renderFaqsTable(currentFaqs);
      } catch (err) {
        showToast(err.message);
      }
    }

    function renderFaqsTable(faqs) {
      if (!faqs.length) {
        tableBody.innerHTML = `<tr><td colspan="6">No FAQs matched your filter.</td></tr>`;
        return;
      }

      tableBody.innerHTML = faqs
        .map(
          (faq) => `
          <tr>
            <td><strong>${escapeHtml(faq.id)}</strong></td>
            <td><span class="badge badge-blue">${escapeHtml(faq.category)}</span></td>
            <td>${escapeHtml(faq.topic)}</td>
            <td>${escapeHtml(faq.question)}</td>
            <td>${escapeHtml(
              faq.answer.length > 110 ? faq.answer.slice(0, 110) + "..." : faq.answer
            )}</td>
            <td>
              <div class="cell-actions">
                <button type="button" class="btn btn-sm edit-faq-btn" data-id="${escapeHtml(
                  faq.id
                )}">Edit</button>
                <button type="button" class="btn btn-sm btn-danger delete-faq-btn" data-id="${escapeHtml(
                  faq.id
                )}">Delete</button>
              </div>
            </td>
          </tr>`
        )
        .join("");

      tableBody.querySelectorAll(".edit-faq-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const faq = currentFaqs.find((f) => f.id === btn.dataset.id);
          if (faq) openFaqModal(faq);
        });
      });

      tableBody.querySelectorAll(".delete-faq-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          pendingDeleteId = btn.dataset.id;
          deleteConfirmText.textContent = `Are you sure you want to delete FAQ ${pendingDeleteId}? This will also refresh AI embeddings.`;
          deleteModal.classList.remove("hidden");
        });
      });
    }

    function openFaqModal(faq = null) {
      faqEditId.value = faq ? faq.id : "";
      faqModalTitle.textContent = faq ? `Edit FAQ (${faq.id})` : "Add New FAQ";
      document.getElementById("faqCategory").value = faq ? faq.category : "";
      document.getElementById("faqTopic").value = faq ? faq.topic : "";
      document.getElementById("faqQuestion").value = faq ? faq.question : "";
      document.getElementById("faqAnswer").value = faq ? faq.answer : "";
      document.getElementById("faqVariations").value = faq
        ? (faq.alternative_questions || []).join("\n")
        : "";
      document.getElementById("faqKeywords").value = faq
        ? (faq.keywords || []).join(", ")
        : "";
      document.getElementById("faqSource").value = faq
        ? faq.source
        : "Sample Campus Handbook (Admin Added)";
      faqModal.classList.remove("hidden");
    }

    function closeFaqModal() {
      faqModal.classList.add("hidden");
    }

    function closeDeleteModal() {
      pendingDeleteId = null;
      deleteModal.classList.add("hidden");
    }

    addFaqBtn.addEventListener("click", () => openFaqModal(null));
    closeFaqModalBtn.addEventListener("click", closeFaqModal);
    cancelFaqModalBtn.addEventListener("click", closeFaqModal);
    closeDeleteModalBtn.addEventListener("click", closeDeleteModal);
    cancelDeleteBtn.addEventListener("click", closeDeleteModal);

    searchInput.addEventListener("input", () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadFaqs, 220);
    });
    categoryFilter.addEventListener("change", loadFaqs);

    faqForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const editId = faqEditId.value.trim();
      const payload = {
        category: document.getElementById("faqCategory").value.trim(),
        topic: document.getElementById("faqTopic").value.trim(),
        question: document.getElementById("faqQuestion").value.trim(),
        answer: document.getElementById("faqAnswer").value.trim(),
        alternative_questions: document
          .getElementById("faqVariations")
          .value.split("\n")
          .map((s) => s.trim())
          .filter(Boolean),
        keywords: document
          .getElementById("faqKeywords")
          .value.split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        source: document.getElementById("faqSource").value.trim(),
      };

      const saveBtn = document.getElementById("saveFaqBtn");
      saveBtn.disabled = true;
      try {
        if (editId) {
          await apiFetch(`/api/admin/faqs/${encodeURIComponent(editId)}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          showToast("FAQ updated and embeddings refreshed.");
        } else {
          await apiFetch("/api/admin/faqs", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          showToast("FAQ added and embeddings refreshed.");
        }
        closeFaqModal();
        await loadFaqs();
      } catch (err) {
        showToast(err.message);
      } finally {
        saveBtn.disabled = false;
      }
    });

    confirmDeleteBtn.addEventListener("click", async () => {
      if (!pendingDeleteId) return;
      confirmDeleteBtn.disabled = true;
      try {
        await apiFetch(`/api/admin/faqs/${encodeURIComponent(pendingDeleteId)}`, {
          method: "DELETE",
        });
        showToast("FAQ deleted and embeddings refreshed.");
        closeDeleteModal();
        await loadFaqs();
      } catch (err) {
        showToast(err.message);
      } finally {
        confirmDeleteBtn.disabled = false;
      }
    });

    loadFaqs();
  }

  // ------------------------------------------------------------------
  // Chat Logs & Unanswered Questions Page
  // ------------------------------------------------------------------

  function initLogsPage() {
    const unansweredBody = document.getElementById("unansweredTableBody");
    const statusFilter = document.getElementById("unansweredStatusFilter");
    const logsBody = document.getElementById("logsTableBody");

    const convertModal = document.getElementById("convertModal");
    const convertForm = document.getElementById("convertForm");
    const closeConvertModalBtn = document.getElementById("closeConvertModalBtn");
    const cancelConvertBtn = document.getElementById("cancelConvertBtn");

    let unansweredItems = [];

    async function loadUnanswered() {
      const status = encodeURIComponent(statusFilter.value);
      try {
        const data = await apiFetch(`/api/admin/unanswered?status=${status}`);
        unansweredItems = data.unanswered || [];
        renderUnanswered();
      } catch (err) {
        showToast(err.message);
      }
    }

    function renderUnanswered() {
      if (!unansweredItems.length) {
        unansweredBody.innerHTML = `<tr><td colspan="6">No unanswered questions for this filter.</td></tr>`;
        return;
      }

      unansweredBody.innerHTML = unansweredItems
        .map((item) => {
          const badgeClass =
            item.status === "resolved"
              ? "badge-green"
              : item.status === "dismissed"
              ? "badge-red"
              : "badge-amber";
          return `
            <tr>
              <td>#${item.id}</td>
              <td>${escapeHtml(item.question)}</td>
              <td>${Number(item.similarity_score).toFixed(3)}</td>
              <td><span class="badge ${badgeClass}">${escapeHtml(item.status)}</span></td>
              <td>${escapeHtml(item.timestamp)}</td>
              <td>
                <div class="cell-actions">
                  ${
                    item.status === "pending"
                      ? `<button type="button" class="btn btn-sm btn-primary convert-btn" data-id="${item.id}">Convert to FAQ</button>
                         <button type="button" class="btn btn-sm dismiss-btn" data-id="${item.id}">Dismiss</button>`
                      : `<span style="color: var(--text-muted); font-size: 12px;">Processed</span>`
                  }
                </div>
              </td>
            </tr>`;
        })
        .join("");

      unansweredBody.querySelectorAll(".convert-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const id = Number(btn.dataset.id);
          const item = unansweredItems.find((x) => x.id === id);
          if (!item) return;
          document.getElementById("convertItemId").value = id;
          document.getElementById("convCategory").value = "";
          document.getElementById("convTopic").value = "";
          document.getElementById("convQuestion").value = item.question;
          document.getElementById("convAnswer").value = "";
          document.getElementById("convKeywords").value = "";
          convertModal.classList.remove("hidden");
        });
      });

      unansweredBody.querySelectorAll(".dismiss-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const id = Number(btn.dataset.id);
          try {
            await apiFetch(`/api/admin/unanswered/${id}`, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ status: "dismissed" }),
            });
            showToast("Marked as dismissed.");
            await loadUnanswered();
          } catch (err) {
            showToast(err.message);
          }
        });
      });
    }

    async function loadLogs() {
      try {
        const data = await apiFetch("/api/admin/logs?limit=200");
        const logs = data.logs || [];
        if (!logs.length) {
          logsBody.innerHTML = `<tr><td colspan="6">No chat interactions logged yet.</td></tr>`;
          return;
        }
        logsBody.innerHTML = logs
          .map((row) => {
            const matchedLabel = row.matched_faq_id
              ? `<span class="badge badge-blue">${escapeHtml(row.matched_faq_id)}</span> ${escapeHtml(
                  row.matched_category || ""
                )}`
              : `<span class="badge badge-amber">Fallback / Clarify</span>`;
            const fb = row.feedback_rating
              ? row.feedback_rating === "up"
                ? `<span class="badge badge-green">Thumbs Up</span>`
                : `<span class="badge badge-red">Thumbs Down</span>`
              : `<span style="color: var(--text-muted);">—</span>`;

            return `
              <tr>
                <td>${escapeHtml(row.timestamp)}</td>
                <td>${escapeHtml(row.user_message)}</td>
                <td>${matchedLabel}</td>
                <td>${Number(row.similarity_score).toFixed(3)}</td>
                <td>${(Number(row.response_time) * 1000).toFixed(0)} ms</td>
                <td>${fb}</td>
              </tr>`;
          })
          .join("");
      } catch (err) {
        showToast(err.message);
      }
    }

    function closeConvertModal() {
      convertModal.classList.add("hidden");
    }

    closeConvertModalBtn.addEventListener("click", closeConvertModal);
    cancelConvertBtn.addEventListener("click", closeConvertModal);
    statusFilter.addEventListener("change", loadUnanswered);

    convertForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const id = document.getElementById("convertItemId").value;
      const submitBtn = document.getElementById("submitConvertBtn");
      submitBtn.disabled = true;

      try {
        await apiFetch(`/api/admin/unanswered/${id}/convert`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            category: document.getElementById("convCategory").value.trim(),
            topic: document.getElementById("convTopic").value.trim(),
            question: document.getElementById("convQuestion").value.trim(),
            answer: document.getElementById("convAnswer").value.trim(),
            keywords: document
              .getElementById("convKeywords")
              .value.split(",")
              .map((s) => s.trim())
              .filter(Boolean),
          }),
        });
        showToast("Unanswered question converted to FAQ and embeddings refreshed.");
        closeConvertModal();
        await loadUnanswered();
      } catch (err) {
        showToast(err.message);
      } finally {
        submitBtn.disabled = false;
      }
    });

    loadUnanswered();
    loadLogs();
  }

  // ------------------------------------------------------------------
  // Init
  // ------------------------------------------------------------------

  document.addEventListener("DOMContentLoaded", () => {
    const savedTheme = localStorage.getItem("campusai_theme") || "light";
    applyTheme(savedTheme);
    refreshIcons();

    if (page === "dashboard") initDashboard();
    if (page === "faqs") initManageFaqs();
    if (page === "logs") initLogsPage();
  });
})();
