/**
 * QUERYRA — Full-Stack RAG Document Intelligence UI (Vanilla JavaScript)
 *
 * Architecture:
 * 1. Backend API Client (FastAPI + PyMuPDF + E5 + ChromaDB + Groq)
 * 2. Contextual Conversation & Document State
 * 3. Pure DOM Render Functions (with interactive source citations)
 * 4. Event Handlers & Drag-and-Drop Upload Pipeline
 */

(() => {
  "use strict";

  // =========================================================================
  // 1. BACKEND API CLIENT
  // =========================================================================
  const API_BASE =
    window.location.protocol === "http:" || window.location.protocol === "https:"
      ? window.location.origin
      : "http://127.0.0.1:8000";

  const ApiClient = {
    async checkHealth() {
      const res = await fetch(`${API_BASE}/health`);
      if (!res.ok) throw new Error(`Health check failed (${res.status})`);
      return res.json();
    },

    async listDocuments() {
      const res = await fetch(`${API_BASE}/api/documents`);
      if (!res.ok) throw new Error(`Failed to load documents (${res.status})`);
      return res.json();
    },

    async listConversations() {
      const res = await fetch(`${API_BASE}/api/conversations`);
      if (!res.ok) throw new Error(`Failed to load conversations (${res.status})`);
      return res.json();
    },

    async saveConversation(conversation) {
      const res = await fetch(
        `${API_BASE}/api/conversations/${encodeURIComponent(conversation.id)}`,
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: conversation.title,
            created_at: conversation.createdAt,
            selected_document_ids: conversation.selectedDocIds,
            messages: conversation.messages.filter((message) => message.role !== "loading"),
          }),
        }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Failed to save conversation (${res.status})`);
      }
      return data;
    },

    async uploadDocument(file) {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch(`${API_BASE}/api/documents/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Upload failed (${res.status})`);
      }
      return data;
    },

    async deleteDocument(documentId) {
      const res = await fetch(
        `${API_BASE}/api/documents/${encodeURIComponent(documentId)}`,
        { method: "DELETE" }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Delete failed (${res.status})`);
      }
      return data;
    },

    async queryChat(question, documentIds) {
      const payload = {
        question,
        document_ids: documentIds && documentIds.length > 0 ? documentIds : null,
      };
      const res = await fetch(`${API_BASE}/api/chat/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Query failed (${res.status})`);
      }
      return data;
    },
  };

  // =========================================================================
  // 2. APPLICATION STATE (Contextual per conversation + Shared Document Library)
  // =========================================================================
  let idCounter = 1;
  function nextId(prefix) {
    idCounter += 1;
    const uniqueId = globalThis.crypto?.randomUUID?.() || `${Date.now()}-${idCounter}`;
    return `${prefix}-${uniqueId}`;
  }

  function createConversation(title = "New Thread") {
    return {
      id: nextId("thread"),
      title,
      createdAt: new Date().toISOString(),
      createdLabel: "Now",
      selectedDocIds: [],
      messages: [],
    };
  }

  const initialThread = createConversation("New Thread");

  const state = {
    conversations: [initialThread],
    activeConversationId: initialThread.id,
    libraryDocuments: [],
    backendHealth: {
      reachable: false,
      groqConfigured: false,
      statusText: "Connecting to API...",
    },
    isUploading: false,
    uploadStatus: null, // { kind: "uploading" | "processing" | "error", text: string }
    isProcessing: false,
    sidebarCollapsed: window.innerWidth <= 768,
    attachMenuOpen: false,
    dragDepth: 0,
  };
  const conversationSaveQueue = new Map();

  function persistConversation(conversation) {
    const previousSave = conversationSaveQueue.get(conversation.id) || Promise.resolve();
    const saveSnapshot = {
      ...conversation,
      selectedDocIds: [...conversation.selectedDocIds],
      messages: conversation.messages.filter((message) => message.role !== "loading"),
    };
    const save = previousSave
      .catch(() => {})
      .then(() => ApiClient.saveConversation(saveSnapshot))
      .catch((err) => {
        showToast(`Conversation history could not be saved: ${err.message}`);
      });
    conversationSaveQueue.set(conversation.id, save);
    return save;
  }

  function getActiveConversation() {
    return (
      state.conversations.find((c) => c.id === state.activeConversationId) ||
      state.conversations[0]
    );
  }

  function getSelectedDocsForActiveThread() {
    const active = getActiveConversation();
    return state.libraryDocuments.filter((doc) =>
      active.selectedDocIds.includes(doc.document_id)
    );
  }

  // =========================================================================
  // 3. DOM REFERENCES
  // =========================================================================
  const appShell = document.getElementById("app-shell");
  const sidebarBackdrop = document.getElementById("sidebar-backdrop");
  const sidebarCollapseBtn = document.getElementById("sidebar-collapse-btn");
  const sidebarExpandBtn = document.getElementById("sidebar-expand-btn");
  const newChatBtn = document.getElementById("new-chat-btn");

  const sidebarDocCount = document.getElementById("sidebar-doc-count");
  const sidebarAddDocBtn = document.getElementById("sidebar-add-doc-btn");
  const uploadProgressBar = document.getElementById("upload-progress-bar");
  const uploadProgressLabel = document.getElementById("upload-progress-label");
  const sidebarDocList = document.getElementById("sidebar-doc-list");
  const conversationList = document.getElementById("conversation-list");

  const connectionPill = document.getElementById("connection-pill");
  const connectionDot = document.getElementById("connection-dot");
  const connectionText = document.getElementById("connection-text");

  const activeThreadTitle = document.getElementById("active-thread-title");
  const contextPillBtn = document.getElementById("context-pill-btn");
  const topbarDocLabel = document.getElementById("topbar-doc-label");

  const chatViewport = document.getElementById("chat-viewport");
  const welcomeView = document.getElementById("welcome-view");
  const messagesContainer = document.getElementById("messages-container");
  const promptChips = document.querySelectorAll(".prompt-chip");

  const composerAttachments = document.getElementById("composer-attachments");
  const pdfFileInput = document.getElementById("pdf-file-input");
  const chatForm = document.getElementById("chat-form");
  const attachMenuBtn = document.getElementById("attach-menu-btn");
  const attachMenu = document.getElementById("attach-menu");
  const clearAttachmentsMenuItem = document.getElementById("clear-attachments-menu-item");
  const messageInput = document.getElementById("message-input");
  const sendBtn = document.getElementById("send-btn");

  const dragOverlay = document.getElementById("drag-overlay");
  const toastEl = document.getElementById("toast");

  // =========================================================================
  // 4. UTILITIES
  // =========================================================================
  let toastTimer = null;

  function showToast(message) {
    if (!toastEl) return;
    toastEl.textContent = message;
    toastEl.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.hidden = true;
    }, 5500);
  }

  function formatUploadDate(isoString) {
    if (!isoString) return "";
    const parsed = new Date(isoString);
    if (Number.isNaN(parsed.getTime())) return "";
    return parsed.toLocaleDateString(undefined, {
      month: "short",
      day: "numeric",
    });
  }

  function formatPagesLabel(pageNumbers) {
    if (!pageNumbers || pageNumbers.length === 0) return "p. ?";
    if (pageNumbers.length === 1) return `p. ${pageNumbers[0]}`;
    return `pp. ${pageNumbers.join(", ")}`;
  }

  function isMobileViewport() {
    return window.innerWidth <= 768;
  }

  function isPdfFile(file) {
    return (
      file.type === "application/pdf" ||
      file.name.toLowerCase().endsWith(".pdf")
    );
  }

  function deriveTitle(text) {
    const cleaned = text.replace(/\s+/g, " ").trim();
    if (cleaned.length <= 34) return cleaned;
    return `${cleaned.slice(0, 34)}...`;
  }

  function appendInlineMarkdown(container, text) {
    const inlinePattern = /(\*\*[^*]+\*\*|__[^_]+__|~~[^~]+~~|`[^`]+`|\*[^*\n]+\*|_[^_\n]+_|\[([^\]]+)\]\(([^)]+)\))/g;
    let offset = 0;
    let match;

    while ((match = inlinePattern.exec(text)) !== null) {
      container.appendChild(document.createTextNode(text.slice(offset, match.index)));
      const token = match[0];
      let element;

      if (token.startsWith("**") || token.startsWith("__")) {
        element = document.createElement("strong");
        element.textContent = token.slice(2, -2);
      } else if (token.startsWith("~~")) {
        element = document.createElement("del");
        element.textContent = token.slice(2, -2);
      } else if (token.startsWith("`")) {
        element = document.createElement("code");
        element.textContent = token.slice(1, -1);
      } else if (token.startsWith("*") || token.startsWith("_")) {
        element = document.createElement("em");
        element.textContent = token.slice(1, -1);
      } else {
        let url;
        try {
          url = new URL(match[3], window.location.href);
        } catch {
          url = null;
        }
        if (url && (url.protocol === "http:" || url.protocol === "https:")) {
          element = document.createElement("a");
          element.href = url.href;
          element.target = "_blank";
          element.rel = "noopener noreferrer";
          element.textContent = match[2];
        } else {
          element = document.createTextNode(token);
        }
      }

      container.appendChild(element);
      offset = inlinePattern.lastIndex;
    }

    container.appendChild(document.createTextNode(text.slice(offset)));
  }

  function renderMarkdown(markdown) {
    const fragment = document.createDocumentFragment();
    const lines = String(markdown || "").replace(/\r\n?/g, "\n").split("\n");
    const isBlockStart = (line) =>
      /^\s*```/.test(line) ||
      /^\s{0,3}#{1,6}\s+/.test(line) ||
      /^\s{0,3}(?:[-*_]\s*){3,}$/.test(line) ||
      /^\s*>/.test(line) ||
      /^\s*(?:[-*+]\s+|\d+[.)]\s+)/.test(line);
    let index = 0;

    while (index < lines.length) {
      const line = lines[index];
      if (!line.trim()) {
        index += 1;
        continue;
      }

      const fence = line.match(/^\s*```([\w+-]*)\s*$/);
      if (fence) {
        index += 1;
        const codeLines = [];
        while (index < lines.length && !/^\s*```\s*$/.test(lines[index])) {
          codeLines.push(lines[index]);
          index += 1;
        }
        if (index < lines.length) index += 1;

        const pre = document.createElement("pre");
        const code = document.createElement("code");
        if (fence[1]) code.className = `language-${fence[1]}`;
        code.textContent = codeLines.join("\n");
        pre.appendChild(code);
        fragment.appendChild(pre);
        continue;
      }

      const heading = line.match(/^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
      if (heading) {
        const element = document.createElement(`h${heading[1].length}`);
        appendInlineMarkdown(element, heading[2]);
        fragment.appendChild(element);
        index += 1;
        continue;
      }

      if (/^\s{0,3}(?:[-*_]\s*){3,}$/.test(line)) {
        fragment.appendChild(document.createElement("hr"));
        index += 1;
        continue;
      }

      const listItem = line.match(/^\s*(?:([-*+])|(\d+[.)]))\s+(.+)$/);
      if (listItem) {
        const ordered = Boolean(listItem[2]);
        const list = document.createElement(ordered ? "ol" : "ul");
        while (index < lines.length) {
          const itemMatch = lines[index].match(/^\s*(?:([-*+])|(\d+[.)]))\s+(.+)$/);
          if (!itemMatch || Boolean(itemMatch[2]) !== ordered) break;
          const item = document.createElement("li");
          appendInlineMarkdown(item, itemMatch[3]);
          list.appendChild(item);
          index += 1;
        }
        fragment.appendChild(list);
        continue;
      }

      if (/^\s*>/.test(line)) {
        const quote = document.createElement("blockquote");
        while (index < lines.length && /^\s*>/.test(lines[index])) {
          const quoteLine = lines[index].replace(/^\s*>\s?/, "");
          if (quote.childNodes.length) quote.appendChild(document.createElement("br"));
          appendInlineMarkdown(quote, quoteLine);
          index += 1;
        }
        fragment.appendChild(quote);
        continue;
      }

      const paragraph = document.createElement("p");
      while (index < lines.length && lines[index].trim() && !isBlockStart(lines[index])) {
        if (paragraph.childNodes.length) paragraph.appendChild(document.createElement("br"));
        appendInlineMarkdown(paragraph, lines[index]);
        index += 1;
      }
      if (!paragraph.childNodes.length) {
        appendInlineMarkdown(paragraph, lines[index]);
        index += 1;
      }
      fragment.appendChild(paragraph);
    }

    return fragment;
  }

  // =========================================================================
  // 5. RENDER FUNCTIONS
  // =========================================================================
  function renderSidebarState() {
    appShell.classList.toggle("is-sidebar-collapsed", state.sidebarCollapsed);
    const mobileOpen = isMobileViewport() && !state.sidebarCollapsed;
    sidebarBackdrop.classList.toggle("is-visible", mobileOpen);
  }

  function renderConnectionStatus() {
    connectionDot.classList.remove("is-online", "is-warning", "is-offline");
    if (!state.backendHealth.reachable) {
      connectionDot.classList.add("is-offline");
      connectionText.textContent = "Backend Offline";
      connectionPill.title = `Cannot reach ${API_BASE}/health`;
    } else if (!state.backendHealth.groqConfigured) {
      connectionDot.classList.add("is-warning");
      connectionText.textContent = "API Ready · Set GROQ_API_KEY";
      connectionPill.title = "Backend connected. Add GROQ_API_KEY in .env for LLM answers.";
    } else {
      connectionDot.classList.add("is-online");
      connectionText.textContent = "Connected · RAG Ready";
      connectionPill.title = "FastAPI, ChromaDB, and Groq are configured.";
    }
  }

  function renderUploadProgress() {
    uploadProgressBar.hidden = !state.isUploading;
    if (state.isUploading && uploadProgressLabel.textContent) {
      topbarDocLabel.textContent = uploadProgressLabel.textContent;
    }
  }

  function renderContextualDocuments() {
    const active = getActiveConversation();
    const docs = state.libraryDocuments;
    const selectedDocs = getSelectedDocsForActiveThread();

    sidebarDocCount.textContent = String(docs.length);

    if (selectedDocs.length > 0) {
      topbarDocLabel.textContent =
        selectedDocs.length === 1
          ? `1 PDF selected`
          : `${selectedDocs.length} PDFs selected`;
    } else if (docs.length > 0) {
      topbarDocLabel.textContent = `All ${docs.length} PDF(s)`;
    } else {
      topbarDocLabel.textContent = "0 PDFs indexed";
    }

    contextPillBtn.classList.toggle("has-docs", selectedDocs.length > 0);
    clearAttachmentsMenuItem.disabled = selectedDocs.length === 0;

    // 1. Sidebar Document Library (with selection toggle + metadata + delete)
    sidebarDocList.innerHTML = "";
    if (docs.length === 0) {
      const empty = document.createElement("div");
      empty.className = "doc-empty";
      empty.textContent = "No PDFs indexed yet. Upload a PDF to begin.";
      sidebarDocList.appendChild(empty);
    } else {
      docs.forEach((doc) => {
        const isSelected = active.selectedDocIds.includes(doc.document_id);
        const item = document.createElement("div");
        item.className = "doc-item";
        if (isSelected) item.classList.add("is-selected");

        const selectBtn = document.createElement("button");
        selectBtn.type = "button";
        selectBtn.className = "doc-select-btn";
        selectBtn.setAttribute(
          "aria-label",
          isSelected
            ? `Exclude ${doc.filename} from this thread`
            : `Include ${doc.filename} in this thread`
        );
        selectBtn.title = isSelected
          ? "Included in thread context (click to remove)"
          : "Click to scope this thread to this document";
        selectBtn.textContent = isSelected ? "✓" : "";
        selectBtn.addEventListener("click", () =>
          toggleDocumentInThread(doc.document_id)
        );

        const info = document.createElement("div");
        info.className = "doc-item-info";

        const name = document.createElement("span");
        name.className = "doc-item-name";
        name.textContent = doc.filename;
        name.title = doc.filename;

        const dateStr = formatUploadDate(doc.uploaded_at);
        const meta = document.createElement("span");
        meta.className = "doc-item-meta";
        meta.textContent = `${doc.total_pages}p · ${doc.chunk_count} chunks · ${doc.status}${dateStr ? ` · ${dateStr}` : ""}`;

        info.appendChild(name);
        info.appendChild(meta);

        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "doc-remove-btn";
        removeBtn.setAttribute("aria-label", `Delete ${doc.filename} from ChromaDB`);
        removeBtn.title = "Delete document from library & ChromaDB";
        removeBtn.textContent = "×";
        removeBtn.addEventListener("click", () =>
          handleDeleteDocument(doc.document_id, doc.filename)
        );

        const actions = document.createElement("div");
        actions.className = "doc-item-actions";
        if (doc.original_file_available) {
          const openLink = document.createElement("a");
          openLink.className = "doc-open-btn";
          openLink.href = `${API_BASE}/api/documents/${encodeURIComponent(doc.document_id)}/file`;
          openLink.target = "_blank";
          openLink.rel = "noopener";
          openLink.setAttribute("aria-label", `Open ${doc.filename}`);
          openLink.title = "Open original PDF";
          openLink.textContent = "↗";
          actions.appendChild(openLink);
        }
        actions.appendChild(removeBtn);

        item.appendChild(selectBtn);
        item.appendChild(info);
        item.appendChild(actions);
        sidebarDocList.appendChild(item);
      });
    }

    // 2. Composer inline selected document chips + live upload/error status
    composerAttachments.innerHTML = "";
    const hasChips = selectedDocs.length > 0;
    const hasUploadStatus = Boolean(state.uploadStatus);
    composerAttachments.hidden = !hasChips && !hasUploadStatus;

    selectedDocs.forEach((doc) => {
      const chip = document.createElement("div");
      chip.className = "attachment-chip";

      const name = document.createElement("span");
      name.className = "attachment-chip-name";
      name.textContent = doc.filename;
      name.title = `${doc.filename} (id: ${doc.document_id})`;

      const meta = document.createElement("span");
      meta.className = "attachment-chip-size";
      meta.textContent = `${doc.total_pages}p · ${doc.chunk_count}c · ${doc.status || "indexed"}`;

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "attachment-chip-remove";
      removeBtn.setAttribute("aria-label", `Detach ${doc.filename} from thread`);
      removeBtn.title = "Detach from this thread (keeps in library)";
      removeBtn.textContent = "×";
      removeBtn.addEventListener("click", () =>
        toggleDocumentInThread(doc.document_id)
      );

      chip.appendChild(name);
      chip.appendChild(meta);
      chip.appendChild(removeBtn);
      composerAttachments.appendChild(chip);
    });

    if (state.uploadStatus) {
      const statusEl = document.createElement("div");
      statusEl.className = "upload-inline-status";
      if (state.uploadStatus.kind === "error") {
        statusEl.classList.add("is-error");
      }

      const msgSpan = document.createElement("span");
      msgSpan.textContent = state.uploadStatus.text;
      statusEl.appendChild(msgSpan);

      if (state.uploadStatus.kind === "error") {
        const dismissBtn = document.createElement("button");
        dismissBtn.type = "button";
        dismissBtn.className = "attachment-chip-remove";
        dismissBtn.setAttribute("aria-label", "Dismiss upload error");
        dismissBtn.textContent = "×";
        dismissBtn.addEventListener("click", () => {
          state.uploadStatus = null;
          renderContextualDocuments();
        });
        statusEl.appendChild(dismissBtn);
      }

      composerAttachments.appendChild(statusEl);
    }
  }

  function renderConversationHistory() {
    conversationList.innerHTML = "";

    state.conversations.forEach((conv) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "conversation-item";
      if (conv.id === state.activeConversationId) {
        btn.classList.add("is-active");
      }

      const title = document.createElement("span");
      title.className = "conversation-title";
      title.textContent = conv.title;

      const meta = document.createElement("span");
      meta.className = "conversation-meta";
      meta.textContent =
        conv.selectedDocIds.length > 0
          ? `${conv.selectedDocIds.length} PDF`
          : conv.createdLabel;

      btn.appendChild(title);
      btn.appendChild(meta);
      btn.addEventListener("click", () => selectConversation(conv.id));

      li.appendChild(btn);
      conversationList.appendChild(li);
    });
  }

  function renderMessages() {
    const active = getActiveConversation();
    activeThreadTitle.textContent = active.title;

    const hasMessages = active.messages.length > 0;
    welcomeView.hidden = hasMessages;
    messagesContainer.hidden = !hasMessages;

    messagesContainer.innerHTML = "";
    if (!hasMessages) return;

    active.messages.forEach((msg) => {
      const row = document.createElement("div");

      if (msg.role === "user") {
        row.className = "message-row message-row--user";

        if (msg.docNames && msg.docNames.length > 0) {
          const tags = document.createElement("div");
          tags.className = "message-attachments-inline";
          msg.docNames.forEach((fileName) => {
            const tag = document.createElement("span");
            tag.className = "inline-doc-tag";
            tag.textContent = fileName;
            tags.appendChild(tag);
          });
          row.appendChild(tags);
        }

        const bubble = document.createElement("div");
        bubble.className = "user-bubble";
        bubble.textContent = msg.text;
        row.appendChild(bubble);
      } else if (msg.role === "loading") {
        row.className = "message-row message-row--system";
        row.innerHTML = `
          <div class="assistant-header">
            <span class="assistant-avatar">Q</span>
            <span>QUERYRA</span>
          </div>
          <div class="loading-row">
            <span class="pulse-dots" aria-hidden="true"><span></span><span></span><span></span></span>
            <span>Retrieving context &amp; generating grounded answer...</span>
          </div>
        `;
      } else if (msg.role === "error") {
        row.className = "message-row message-row--system";

        const header = document.createElement("div");
        header.className = "assistant-header";
        const avatar = document.createElement("span");
        avatar.className = "assistant-avatar";
        avatar.textContent = "Q";
        const label = document.createElement("span");
        label.textContent = "QUERYRA · Error";
        header.appendChild(avatar);
        header.appendChild(label);

        const errBody = document.createElement("div");
        errBody.className = "error-notice-body";
        errBody.textContent = msg.text;

        row.appendChild(header);
        row.appendChild(errBody);
      } else {
        row.className = "message-row message-row--system";

        const header = document.createElement("div");
        header.className = "assistant-header";
        const avatar = document.createElement("span");
        avatar.className = "assistant-avatar";
        avatar.textContent = "Q";
        const label = document.createElement("span");
        label.textContent = msg.grounded
          ? `QUERYRA · ${msg.modelName || "Grounded"}`
          : "QUERYRA · No Matching Context";
        header.appendChild(avatar);
        header.appendChild(label);

        const body = document.createElement("div");
        body.className = "assistant-answer-body";
        body.appendChild(renderMarkdown(msg.text));

        row.appendChild(header);
        row.appendChild(body);

        // Interactive Citation Strip & Source Excerpt Preview
        if (msg.citations && msg.citations.length > 0) {
          const strip = document.createElement("div");
          strip.className = "citation-strip";

          const previewCard = document.createElement("div");
          previewCard.className = "citation-preview-card";
          previewCard.hidden = msg.activeCitationIndex == null;

          const renderPreview = (citation) => {
            previewCard.innerHTML = "";
            if (!citation) {
              previewCard.hidden = true;
              return;
            }
            const previewHead = document.createElement("div");
            previewHead.className = "citation-preview-header";

            const titleSpan = document.createElement("span");
            const sec = citation.section_title ? ` · ${citation.section_title}` : "";
            titleSpan.textContent = `[${citation.source_index}] ${citation.filename} (${formatPagesLabel(citation.page_numbers)})${sec}`;

            const simSpan = document.createElement("span");
            simSpan.textContent = `Similarity: ${(citation.similarity * 100).toFixed(1)}%`;

            previewHead.appendChild(titleSpan);
            previewHead.appendChild(simSpan);

            const excerptP = document.createElement("p");
            excerptP.className = "citation-preview-text";
            excerptP.textContent = citation.excerpt;

            previewCard.appendChild(previewHead);
            previewCard.appendChild(excerptP);
            previewCard.hidden = false;
          };

          msg.citations.forEach((cit, idx) => {
            const pill = document.createElement("button");
            pill.type = "button";
            pill.className = "citation-pill";
            if (msg.activeCitationIndex === idx) {
              pill.classList.add("is-active");
            }
            pill.textContent = `[${cit.source_index}] ${cit.filename} · ${formatPagesLabel(cit.page_numbers)}`;
            pill.title = "Click to inspect retrieved source excerpt";
            pill.addEventListener("click", () => {
              msg.activeCitationIndex =
                msg.activeCitationIndex === idx ? null : idx;
              renderMessages();
            });
            strip.appendChild(pill);
          });

          if (
            msg.activeCitationIndex != null &&
            msg.citations[msg.activeCitationIndex]
          ) {
            renderPreview(msg.citations[msg.activeCitationIndex]);
          }

          row.appendChild(strip);
          row.appendChild(previewCard);
        }
      }

      messagesContainer.appendChild(row);
    });

    chatViewport.scrollTop = chatViewport.scrollHeight;
  }

  function updateComposerControls() {
    const hasText = messageInput.value.trim().length > 0;
    sendBtn.disabled = !hasText || state.isProcessing;
    messageInput.disabled = state.isProcessing;
  }

  function renderAll() {
    renderSidebarState();
    renderConnectionStatus();
    renderUploadProgress();
    renderContextualDocuments();
    renderConversationHistory();
    renderMessages();
    updateComposerControls();
  }

  // =========================================================================
  // 6. BACKEND SYNC & USER ACTIONS
  // =========================================================================
  async function syncBackendState() {
    try {
      const health = await ApiClient.checkHealth();
      state.backendHealth = {
        reachable: true,
        groqConfigured: Boolean(health.groq_configured),
        statusText: "Connected",
      };
      const lib = await ApiClient.listDocuments();
      state.libraryDocuments = lib.documents || [];
    } catch {
      state.backendHealth = {
        reachable: false,
        groqConfigured: false,
        statusText: "Backend Offline",
      };
    }
    renderAll();
  }

  async function loadConversationHistory() {
    try {
      const conversations = await ApiClient.listConversations();
      if (conversations.length > 0) {
        state.conversations = conversations.map((conversation) => ({
          id: conversation.id,
          title: conversation.title,
          createdAt: conversation.created_at,
          createdLabel: formatUploadDate(conversation.updated_at) || "Saved",
          selectedDocIds: conversation.selected_document_ids || [],
          messages: conversation.messages || [],
        }));
        state.activeConversationId = state.conversations[0].id;
      } else {
        await persistConversation(getActiveConversation());
      }
      renderAll();
    } catch (err) {
      showToast(`Conversation history could not be loaded: ${err.message}`);
    }
  }

  function setAttachMenuOpen(open) {
    state.attachMenuOpen = open;
    attachMenu.hidden = !open;
    attachMenuBtn.setAttribute("aria-expanded", String(open));
  }

  function toggleDocumentInThread(documentId) {
    const active = getActiveConversation();
    if (active.selectedDocIds.includes(documentId)) {
      active.selectedDocIds = active.selectedDocIds.filter((id) => id !== documentId);
    } else {
      active.selectedDocIds = [...active.selectedDocIds, documentId];
    }
    renderContextualDocuments();
    renderConversationHistory();
    persistConversation(active);
  }

  function clearActiveThreadFilter() {
    const active = getActiveConversation();
    active.selectedDocIds = [];
    renderContextualDocuments();
    renderConversationHistory();
    persistConversation(active);
    showToast("Cleared pinned document filter for this thread.");
  }

  async function handleFileUploads(fileList) {
    const files = Array.from(fileList);
    if (files.length === 0) return;

    const active = getActiveConversation();
    let uploadedCount = 0;

    for (const file of files) {
      if (!isPdfFile(file)) {
        const errMsg = `Upload failed (${file.name}): only .pdf files are supported.`;
        state.uploadStatus = { kind: "error", text: errMsg };
        showToast(errMsg);
        renderContextualDocuments();
        continue;
      }

      state.isUploading = true;
      uploadProgressLabel.textContent = `Uploading ${file.name}...`;
      state.uploadStatus = { kind: "uploading", text: `Uploading ${file.name}...` };
      renderUploadProgress();
      renderContextualDocuments();

      // Brief stage transition to reflect backend extraction/chunking/embedding
      const processingTimer = setTimeout(() => {
        if (state.isUploading) {
          uploadProgressLabel.textContent = `Processing document (${file.name})...`;
          state.uploadStatus = {
            kind: "processing",
            text: `Processing & indexing ${file.name}...`,
          };
          renderUploadProgress();
          renderContextualDocuments();
        }
      }, 400);

      try {
        const res = await ApiClient.uploadDocument(file);
        clearTimeout(processingTimer);

        if (!res.document_id) {
          throw new Error("Backend did not return a document_id.");
        }

        // Immediately record confirmed document in library + active thread attachment state
        const newDocRecord = {
          document_id: res.document_id,
          filename: res.filename,
          total_pages: res.total_pages,
          chunk_count: res.chunk_count,
          uploaded_at: res.uploaded_at || new Date().toISOString(),
          status: res.status || "indexed",
        };

        const existingIdx = state.libraryDocuments.findIndex(
          (d) => d.document_id === newDocRecord.document_id
        );
        if (existingIdx >= 0) {
          state.libraryDocuments[existingIdx] = newDocRecord;
        } else {
          state.libraryDocuments.unshift(newDocRecord);
        }

        if (!active.selectedDocIds.includes(res.document_id)) {
          active.selectedDocIds.push(res.document_id);
        }

        uploadedCount += 1;
        state.uploadStatus = null;
        if (res.duplicate) {
          showToast("This document is already in your library.");
        } else {
          showToast(
            `Uploaded "${res.filename}" (${res.total_pages} pages, ${res.chunk_count} chunks).`
          );
        }
        await persistConversation(active);
      } catch (err) {
        clearTimeout(processingTimer);
        const errMsg = `Upload failed (${file.name}): ${err.message}`;
        state.uploadStatus = { kind: "error", text: errMsg };
        showToast(errMsg);
      }
    }

    state.isUploading = false;
    renderUploadProgress();
    renderContextualDocuments();
    renderConversationHistory();
    if (uploadedCount > 0) {
      await syncBackendState();
    }
  }

  async function handleDeleteDocument(documentId, filename) {
    try {
      await ApiClient.deleteDocument(documentId);
      state.conversations.forEach((conv) => {
        conv.selectedDocIds = conv.selectedDocIds.filter((id) => id !== documentId);
        persistConversation(conv);
      });
      showToast(`Deleted "${filename}" from ChromaDB.`);
      await syncBackendState();
    } catch (err) {
      showToast(`Delete failed: ${err.message}`);
    }
  }

  function createNewThread() {
    if (state.isProcessing) return;

    const current = getActiveConversation();
    if (current.messages.length === 0 && current.selectedDocIds.length === 0) {
      messageInput.focus();
      showToast("You are already on an empty thread.");
      return;
    }

    const thread = createConversation("New Thread");
    state.conversations.unshift(thread);
    state.activeConversationId = thread.id;
    persistConversation(thread);
    messageInput.value = "";
    messageInput.style.height = "auto";
    setAttachMenuOpen(false);

    if (isMobileViewport()) {
      state.sidebarCollapsed = true;
    }

    renderAll();
    messageInput.focus();
  }

  function selectConversation(conversationId) {
    if (state.isProcessing) return;
    state.activeConversationId = conversationId;
    setAttachMenuOpen(false);

    if (isMobileViewport()) {
      state.sidebarCollapsed = true;
    }

    renderAll();
  }

  async function handleQuerySubmit(rawQuery) {
    const query = rawQuery.trim();
    if (!query || state.isProcessing) return;

    const active = getActiveConversation();
    if (state.libraryDocuments.length === 0) {
      showToast("Upload at least one PDF document before asking a question.");
      return;
    }

    if (active.messages.length === 0) {
      active.title = deriveTitle(query);
    }

    const scopedDocs = getSelectedDocsForActiveThread();
    const docNames = scopedDocs.map((d) => d.filename);
    const docIdsToQuery = scopedDocs.map((d) => d.document_id);

    active.messages.push({
      role: "user",
      text: query,
      docNames,
    });
    await persistConversation(active);

    state.isProcessing = true;
    active.messages.push({ role: "loading", text: "" });

    messageInput.value = "";
    messageInput.style.height = "auto";
    setAttachMenuOpen(false);
    renderAll();

    try {
      const response = await ApiClient.queryChat(query, docIdsToQuery);
      active.messages = active.messages.filter((m) => m.role !== "loading");
      active.messages.push({
        role: "assistant",
        text: response.answer,
        grounded: Boolean(response.grounded),
        modelName: response.model_name,
        citations: response.citations || [],
        activeCitationIndex:
          response.citations && response.citations.length > 0 ? 0 : null,
      });
    } catch (err) {
      active.messages = active.messages.filter((m) => m.role !== "loading");
      active.messages.push({
        role: "error",
        text: err.message || "Failed to get response from QUERYRA backend.",
      });
    } finally {
      state.isProcessing = false;
      await persistConversation(active);
      renderAll();
      messageInput.focus();
    }
  }

  // =========================================================================
  // 7. EVENT LISTENERS
  // =========================================================================
  sidebarCollapseBtn.addEventListener("click", () => {
    state.sidebarCollapsed = true;
    renderSidebarState();
  });

  sidebarExpandBtn.addEventListener("click", () => {
    state.sidebarCollapsed = false;
    renderSidebarState();
  });

  sidebarBackdrop.addEventListener("click", () => {
    state.sidebarCollapsed = true;
    renderSidebarState();
  });

  contextPillBtn.addEventListener("click", () => {
    if (state.sidebarCollapsed) {
      state.sidebarCollapsed = false;
      renderSidebarState();
    } else {
      pdfFileInput.click();
    }
  });

  newChatBtn.addEventListener("click", createNewThread);
  sidebarAddDocBtn.addEventListener("click", () => pdfFileInput.click());

  attachMenuBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    setAttachMenuOpen(!state.attachMenuOpen);
  });

  attachMenu.addEventListener("click", async (event) => {
    const item = event.target.closest(".attach-menu-item");
    if (!item || item.disabled) return;

    const action = item.dataset.action;
    setAttachMenuOpen(false);

    if (action === "upload-pdf") {
      pdfFileInput.click();
    } else if (action === "clear-pdfs") {
      clearActiveThreadFilter();
    } else if (action === "refresh-library") {
      await syncBackendState();
      showToast("Synced document library from ChromaDB.");
    }
  });

  document.addEventListener("click", (event) => {
    if (
      state.attachMenuOpen &&
      !attachMenu.contains(event.target) &&
      !attachMenuBtn.contains(event.target)
    ) {
      setAttachMenuOpen(false);
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.attachMenuOpen) {
      setAttachMenuOpen(false);
    }
  });

  pdfFileInput.addEventListener("change", async () => {
    if (pdfFileInput.files && pdfFileInput.files.length > 0) {
      // Snapshot FileList into an Array BEFORE clearing input.value (Chrome clears live FileLists)
      const files = Array.from(pdfFileInput.files);
      pdfFileInput.value = "";
      await handleFileUploads(files);
    }
  });

  promptChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      messageInput.value = chip.dataset.prompt || "";
      messageInput.dispatchEvent(new Event("input"));
      messageInput.focus();
    });
  });

  messageInput.addEventListener("input", () => {
    messageInput.style.height = "auto";
    messageInput.style.height = `${Math.min(messageInput.scrollHeight, 150)}px`;
    updateComposerControls();
  });

  messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!sendBtn.disabled) {
        chatForm.requestSubmit();
      }
    }
  });

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    handleQuerySubmit(messageInput.value);
  });

  // Full-window drag-and-drop for PDF upload & indexing
  window.addEventListener("dragenter", (event) => {
    if (event.dataTransfer?.types?.includes("Files")) {
      event.preventDefault();
      state.dragDepth += 1;
      dragOverlay.hidden = false;
    }
  });

  window.addEventListener("dragover", (event) => {
    if (event.dataTransfer?.types?.includes("Files")) {
      event.preventDefault();
    }
  });

  window.addEventListener("dragleave", () => {
    if (state.dragDepth > 0) {
      state.dragDepth -= 1;
    }
    if (state.dragDepth === 0) {
      dragOverlay.hidden = true;
    }
  });

  window.addEventListener("drop", async (event) => {
    event.preventDefault();
    state.dragDepth = 0;
    dragOverlay.hidden = true;
    if (event.dataTransfer?.files?.length) {
      await handleFileUploads(event.dataTransfer.files);
    }
  });

  window.addEventListener("resize", () => {
    if (isMobileViewport() && !state.sidebarCollapsed) {
      sidebarBackdrop.classList.add("is-visible");
    } else if (!isMobileViewport()) {
      sidebarBackdrop.classList.remove("is-visible");
    }
  });

  // Initial render + live backend sync
  renderAll();
  syncBackendState();
  loadConversationHistory();
})();
