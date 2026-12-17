/**
 * chat.js - Frontend logic for CampusAI user chat interface
 */

(() => {
  "use strict";

  // DOM Elements
  const sidebar = document.getElementById("sidebar");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  const openSidebarBtn = document.getElementById("openSidebarBtn");
  const closeSidebarBtn = document.getElementById("closeSidebarBtn");

  const newChatBtn = document.getElementById("newChatBtn");
  const searchInput = document.getElementById("searchConversations");
  const conversationList = document.getElementById("conversationList");
  const clearChatBtn = document.getElementById("clearChatBtn");
  const activeChatTitle = document.getElementById("activeChatTitle");

  const chatScrollArea = document.getElementById("chatScrollArea");
  const welcomeScreen = document.getElementById("welcomeScreen");
  const messagesContainer = document.getElementById("messagesContainer");
  const suggestedGrid = document.getElementById("suggestedQuestionsGrid");

  const chatForm = document.getElementById("chatForm");
  const messageInput = document.getElementById("messageInput");
  const sendBtn = document.getElementById("sendBtn");
  const micBtn = document.getElementById("micBtn");

  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const settingsBtn = document.getElementById("settingsBtn");
  const settingsModal = document.getElementById("settingsModal");
  const closeSettingsBtn = document.getElementById("closeSettingsBtn");
  const themeSelect = document.getElementById("themeSelect");
  const toastEl = document.getElementById("toast");

  // Application State
  let currentConversationId = null;
  let isSending = false;
  let toastTimer = null;
  let searchDebounce = null;
  let recognition = null;
  let isRecording = false;

  // ------------------------------------------------------------------
  // Utilities
  // ------------------------------------------------------------------

  function refreshIcons() {
    if (window.lucide) {
      window.lucide.createIcons();
    }
  }

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.classList.add("hidden");
    }, 2600);
  }

  function formatTimestamp(tsString) {
    if (!tsString) {
      return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }
    // Parse "YYYY-MM-DD HH:MM:SS" UTC string into local display time
    const iso = tsString.includes("T") ? tsString : tsString.replace(" ", "T") + "Z";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return tsString;
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
    });
  }

  function autoResizeInput() {
    messageInput.style.height = "auto";
    messageInput.style.height = Math.min(messageInput.scrollHeight, 150) + "px";
    sendBtn.disabled = isSending || !messageInput.value.trim();
  }

  // ------------------------------------------------------------------
  // Theme Handling
  // ------------------------------------------------------------------

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    localStorage.setItem("campusai_theme", resolved);
    themeSelect.value = resolved;
    const iconName = resolved === "dark" ? "sun" : "moon";
    themeToggleBtn.innerHTML = `<i data-lucide="${iconName}"></i>`;
    refreshIcons();
  }

  // ------------------------------------------------------------------
  // Mobile Sidebar Drawer
  // ------------------------------------------------------------------

  function openSidebar() {
    sidebar.classList.add("open");
    sidebarBackdrop.classList.add("open");
  }

  function closeSidebar() {
    sidebar.classList.remove("open");
    sidebarBackdrop.classList.remove("open");
  }

  // ------------------------------------------------------------------
  // Conversations API
  // ------------------------------------------------------------------

  async function loadConversations(query = "") {
    try {
      const url = query
        ? `/api/conversations?q=${encodeURIComponent(query)}`
        : "/api/conversations";
      const res = await fetch(url);
      if (!res.ok) return;
      const data = await res.json();
      renderConversationList(data.conversations || []);
    } catch (err) {
      console.error("Failed to load conversations:", err);
    }
  }

  function renderConversationList(conversations) {
    conversationList.innerHTML = "";
    if (!conversations.length) {
      const empty = document.createElement("div");
      empty.className = "conversation-empty";
      empty.textContent = searchInput.value.trim()
        ? "No matching conversations."
        : "No conversations yet.";
      conversationList.appendChild(empty);
      return;
    }

    conversations.forEach((conv) => {
      const item = document.createElement("div");
      item.className =
        "conv-item" + (conv.conversation_id === currentConversationId ? " active" : "");

      const mainBtn = document.createElement("div");
      mainBtn.className = "conv-item-main";
      mainBtn.innerHTML = `<i data-lucide="message-square"></i>`;

      const titleSpan = document.createElement("span");
      titleSpan.className = "conv-item-title";
      titleSpan.textContent = conv.title || "New Conversation";
      mainBtn.appendChild(titleSpan);

      item.addEventListener("click", () => {
        selectConversation(conv.conversation_id);
        closeSidebar();
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "conv-delete-btn";
      delBtn.title = "Delete conversation";
      delBtn.setAttribute("aria-label", "Delete conversation");
      delBtn.innerHTML = `<i data-lucide="trash-2"></i>`;
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteConversation(conv.conversation_id);
      });

      item.appendChild(mainBtn);
      item.appendChild(delBtn);
      conversationList.appendChild(item);
    });

    refreshIcons();
  }

  async function startNewChat() {
    try {
      const res = await fetch("/api/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "New Conversation" }),
      });
      if (!res.ok) throw new Error("Failed to create conversation");
      const data = await res.json();
      currentConversationId = data.conversation.conversation_id;
      activeChatTitle.textContent = data.conversation.title;
      messagesContainer.innerHTML = "";
      messagesContainer.classList.add("hidden");
      welcomeScreen.classList.remove("hidden");
      await loadConversations(searchInput.value);
      messageInput.focus();
      closeSidebar();
    } catch (err) {
      showToast("Could not create a new conversation.");
    }
  }

  async function selectConversation(conversationId) {
    try {
      const res = await fetch(`/api/conversations/${encodeURIComponent(conversationId)}`);
      if (!res.ok) {
        showToast("Conversation could not be loaded.");
        return;
      }
      const data = await res.json();
      currentConversationId = data.conversation.conversation_id;
      activeChatTitle.textContent = data.conversation.title || "New Conversation";

      messagesContainer.innerHTML = "";
      const messages = data.messages || [];

      if (messages.length === 0) {
        messagesContainer.classList.add("hidden");
        welcomeScreen.classList.remove("hidden");
      } else {
        welcomeScreen.classList.add("hidden");
        messagesContainer.classList.remove("hidden");
        messages.forEach((m) => {
          appendTurnElements({
            messageId: m.message_id,
            userMessage: m.user_message,
            botResponse: m.bot_response,
            timestamp: m.timestamp,
            feedbackRating: m.feedback_rating,
            suggestions: [],
          });
        });
        scrollToBottom();
      }

      await loadConversations(searchInput.value);
    } catch (err) {
      showToast("Error loading conversation history.");
    }
  }

  async function deleteConversation(conversationId) {
    try {
      const res = await fetch(`/api/conversations/${encodeURIComponent(conversationId)}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        showToast("Failed to delete conversation.");
        return;
      }

      if (currentConversationId === conversationId) {
        currentConversationId = null;
        activeChatTitle.textContent = "New Conversation";
        messagesContainer.innerHTML = "";
        messagesContainer.classList.add("hidden");
        welcomeScreen.classList.remove("hidden");
      }

      showToast("Conversation deleted.");
      await loadConversations(searchInput.value);
    } catch (err) {
      showToast("Failed to delete conversation.");
    }
  }

  async function clearCurrentConversation() {
    if (!currentConversationId) {
      messagesContainer.innerHTML = "";
      messagesContainer.classList.add("hidden");
      welcomeScreen.classList.remove("hidden");
      return;
    }

    try {
      const res = await fetch(
        `/api/conversations/${encodeURIComponent(currentConversationId)}/clear`,
        { method: "POST" }
      );
      if (!res.ok) {
        showToast("Could not clear conversation.");
        return;
      }
      activeChatTitle.textContent = "New Conversation";
      messagesContainer.innerHTML = "";
      messagesContainer.classList.add("hidden");
      welcomeScreen.classList.remove("hidden");
      showToast("Conversation cleared.");
      await loadConversations(searchInput.value);
    } catch (err) {
      showToast("Error clearing conversation.");
    }
  }

  // ------------------------------------------------------------------
  // Rendering Messages
  // ------------------------------------------------------------------

  function createUserMessageRow(text, timestamp) {
    const row = document.createElement("div");
    row.className = "message-row user";

    const wrap = document.createElement("div");
    wrap.className = "message-content-wrap";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = text;

    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.textContent = formatTimestamp(timestamp);

    wrap.appendChild(bubble);
    wrap.appendChild(meta);

    const avatar = document.createElement("div");
    avatar.className = "avatar user";
    avatar.textContent = "You";

    row.appendChild(wrap);
    row.appendChild(avatar);
    return row;
  }

  function createBotMessageRow({
    messageId,
    botResponse,
    timestamp,
    feedbackRating,
    suggestions,
  }) {
    const row = document.createElement("div");
    row.className = "message-row bot";

    const avatar = document.createElement("div");
    avatar.className = "avatar bot";
    avatar.textContent = "AI";

    const wrap = document.createElement("div");
    wrap.className = "message-content-wrap";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = botResponse;

    if (Array.isArray(suggestions) && suggestions.length > 0) {
      const chipsWrap = document.createElement("div");
      chipsWrap.className = "clarification-chips";
      suggestions.forEach((s) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "chip-btn";
        chip.textContent = s.question;
        chip.addEventListener("click", () => {
          sendMessage(s.question);
        });
        chipsWrap.appendChild(chip);
      });
      bubble.appendChild(chipsWrap);
    }

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const timeSpan = document.createElement("span");
    timeSpan.textContent = formatTimestamp(timestamp);
    meta.appendChild(timeSpan);

    const actions = document.createElement("div");
    actions.className = "message-actions";

    // Copy button
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "msg-action-btn";
    copyBtn.title = "Copy response";
    copyBtn.innerHTML = `<i data-lucide="copy"></i><span>Copy</span>`;
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(botResponse);
        copyBtn.innerHTML = `<i data-lucide="check"></i><span>Copied</span>`;
        refreshIcons();
        setTimeout(() => {
          copyBtn.innerHTML = `<i data-lucide="copy"></i><span>Copy</span>`;
          refreshIcons();
        }, 1600);
      } catch {
        showToast("Unable to copy text.");
      }
    });
    actions.appendChild(copyBtn);

    // Feedback buttons (thumbs up / down)
    if (messageId) {
      const upBtn = document.createElement("button");
      upBtn.type = "button";
      upBtn.className =
        "msg-action-btn" + (feedbackRating === "up" ? " active-up" : "");
      upBtn.title = "Helpful";
      upBtn.setAttribute("aria-label", "Thumbs up");
      upBtn.innerHTML = `<i data-lucide="thumbs-up"></i>`;

      const downBtn = document.createElement("button");
      downBtn.type = "button";
      downBtn.className =
        "msg-action-btn" + (feedbackRating === "down" ? " active-down" : "");
      downBtn.title = "Not helpful";
      downBtn.setAttribute("aria-label", "Thumbs down");
      downBtn.innerHTML = `<i data-lucide="thumbs-down"></i>`;

      upBtn.addEventListener("click", () => sendFeedback(messageId, "up", upBtn, downBtn));
      downBtn.addEventListener("click", () =>
        sendFeedback(messageId, "down", upBtn, downBtn)
      );

      actions.appendChild(upBtn);
      actions.appendChild(downBtn);
    }

    meta.appendChild(actions);
    wrap.appendChild(bubble);
    wrap.appendChild(meta);

    row.appendChild(avatar);
    row.appendChild(wrap);
    return row;
  }

  function appendTurnElements(turnData) {
    const group = document.createElement("div");
    group.className = "message-group";
    group.appendChild(createUserMessageRow(turnData.userMessage, turnData.timestamp));
    group.appendChild(createBotMessageRow(turnData));
    messagesContainer.appendChild(group);
    refreshIcons();
  }

  function createTypingIndicatorRow() {
    const row = document.createElement("div");
    row.className = "message-row bot";
    row.id = "typingIndicatorRow";

    const avatar = document.createElement("div");
    avatar.className = "avatar bot";
    avatar.textContent = "AI";

    const wrap = document.createElement("div");
    wrap.className = "message-content-wrap";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.innerHTML = `<div class="typing-dots" aria-label="CampusAI is typing"><span></span><span></span><span></span></div>`;

    wrap.appendChild(bubble);
    row.appendChild(avatar);
    row.appendChild(wrap);
    return row;
  }

  // ------------------------------------------------------------------
  // Sending Messages & Feedback
  // ------------------------------------------------------------------

  async function sendMessage(text) {
    const trimmed = (text || "").trim();
    if (!trimmed || isSending) return;

    isSending = true;
    sendBtn.disabled = true;
    messageInput.value = "";
    autoResizeInput();

    welcomeScreen.classList.add("hidden");
    messagesContainer.classList.remove("hidden");

    // Optimistically show user message + typing indicator
    const pendingGroup = document.createElement("div");
    pendingGroup.className = "message-group";
    pendingGroup.appendChild(createUserMessageRow(trimmed, null));
    const typingRow = createTypingIndicatorRow();
    pendingGroup.appendChild(typingRow);
    messagesContainer.appendChild(pendingGroup);
    scrollToBottom();

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          conversation_id: currentConversationId,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Failed to get response.");
      }

      currentConversationId = data.conversation_id;
      activeChatTitle.textContent = data.conversation_title || "Conversation";

      typingRow.remove();
      pendingGroup.appendChild(
        createBotMessageRow({
          messageId: data.message_id,
          botResponse: data.bot_response,
          timestamp: data.timestamp,
          feedbackRating: null,
          suggestions: data.suggestions || [],
        })
      );
      refreshIcons();
      scrollToBottom();
      await loadConversations(searchInput.value);
    } catch (err) {
      typingRow.remove();
      pendingGroup.appendChild(
        createBotMessageRow({
          messageId: null,
          botResponse:
            err.message || "Something went wrong while contacting the server.",
          timestamp: null,
          feedbackRating: null,
          suggestions: [],
        })
      );
      refreshIcons();
      scrollToBottom();
    } finally {
      isSending = false;
      autoResizeInput();
      messageInput.focus();
    }
  }

  async function sendFeedback(messageId, rating, upBtn, downBtn) {
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message_id: messageId, rating }),
      });
      if (!res.ok) {
        showToast("Could not save feedback.");
        return;
      }
      upBtn.classList.toggle("active-up", rating === "up");
      downBtn.classList.toggle("active-down", rating === "down");
      showToast("Feedback saved. Thank you!");
    } catch {
      showToast("Error submitting feedback.");
    }
  }

  // ------------------------------------------------------------------
  // Optional Voice Input (Web Speech API)
  // ------------------------------------------------------------------

  function initSpeechRecognition() {
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      micBtn.title = "Voice input is not supported in this browser";
      micBtn.addEventListener("click", () => {
        showToast("Voice input requires a browser supporting Speech Recognition.");
      });
      return;
    }

    recognition = new SpeechRecognition();
    recognition.lang = "en-IN";
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      isRecording = true;
      micBtn.classList.add("recording");
    };

    recognition.onend = () => {
      isRecording = false;
      micBtn.classList.remove("recording");
    };

    recognition.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      if (transcript) {
        messageInput.value = (messageInput.value + " " + transcript).trim();
        autoResizeInput();
        messageInput.focus();
      }
    };

    recognition.onerror = () => {
      isRecording = false;
      micBtn.classList.remove("recording");
      showToast("Could not capture voice input.");
    };

    micBtn.addEventListener("click", () => {
      if (isRecording) {
        recognition.stop();
      } else {
        recognition.start();
      }
    });
  }

  // ------------------------------------------------------------------
  // Event Listeners & Initialization
  // ------------------------------------------------------------------

  function bindEvents() {
    openSidebarBtn.addEventListener("click", openSidebar);
    closeSidebarBtn.addEventListener("click", closeSidebar);
    sidebarBackdrop.addEventListener("click", closeSidebar);

    newChatBtn.addEventListener("click", startNewChat);
    clearChatBtn.addEventListener("click", clearCurrentConversation);

    searchInput.addEventListener("input", () => {
      clearTimeout(searchDebounce);
      searchDebounce = setTimeout(() => {
        loadConversations(searchInput.value);
      }, 220);
    });

    if (suggestedGrid) {
      suggestedGrid.querySelectorAll(".suggested-card").forEach((btn) => {
        btn.addEventListener("click", () => {
          const q = btn.getAttribute("data-question");
          sendMessage(q);
        });
      });
    }

    messageInput.addEventListener("input", autoResizeInput);
    messageInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (messageInput.value.trim()) {
          sendMessage(messageInput.value);
        }
      }
    });

    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      if (messageInput.value.trim()) {
        sendMessage(messageInput.value);
      }
    });

    themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });

    themeSelect.addEventListener("change", () => {
      applyTheme(themeSelect.value);
    });

    settingsBtn.addEventListener("click", () => {
      settingsModal.classList.remove("hidden");
    });

    closeSettingsBtn.addEventListener("click", () => {
      settingsModal.classList.add("hidden");
    });

    settingsModal.addEventListener("click", (e) => {
      if (e.target === settingsModal) {
        settingsModal.classList.add("hidden");
      }
    });
  }

  function init() {
    const savedTheme = localStorage.getItem("campusai_theme") || "light";
    applyTheme(savedTheme);
    bindEvents();
    initSpeechRecognition();
    loadConversations();
    refreshIcons();
    autoResizeInput();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
