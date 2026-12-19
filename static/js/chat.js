(function () {
  var state = {
    conversationId: null,
    attachedDocIds: [],
    docs: [],
    abortController: null,
  };

  var convListEl = document.getElementById('conv-list');
  var chatContainer = document.getElementById('chat-container');
  var chatScroll = document.getElementById('chat-scroll');
  var welcomePanel = document.getElementById('welcome-panel');
  var chatInput = document.getElementById('chat-input');
  var sendBtn = document.getElementById('send-btn');
  var cancelBtn = document.getElementById('cancel-btn');
  var modelSelector = document.getElementById('model-selector');
  var webCheckbox = document.getElementById('web-search-toggle');
  var attachedPills = document.getElementById('attached-pills');
  var composerBox = document.getElementById('composer-box');

  function escapeHtml(str) {
    return String(str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatInlineMarkdown(escapedLine) {
    var s = escapedLine;
    // Inline math $...$
    s = s.replace(/\$([^$\n]+)\$/g, function (_, expr) {
      return '<span class="math-inline">' + expr + '</span>';
    });
    // Inline code `...`
    s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
    // Bold & italic
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    return s;
  }

  function parseTableBlock(lines, startIdx) {
    var headerLine = lines[startIdx];
    var sepLine = lines[startIdx + 1];
    if (!sepLine || !/^\s*\|?(\s*:?-+:?\s*\|)+\s*:?-*:?\s*\|?\s*$/.test(sepLine)) {
      return null;
    }

    function splitCells(line) {
      return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(function (c) {
        return formatInlineMarkdown(escapeHtml(c.trim()));
      });
    }

    var headers = splitCells(headerLine);
    var rows = [];
    var idx = startIdx + 2;
    while (idx < lines.length && /\|/.test(lines[idx]) && lines[idx].trim() !== '') {
      rows.push(splitCells(lines[idx]));
      idx++;
    }

    var html = '<table><thead><tr>' + headers.map(function (h) { return '<th>' + h + '</th>'; }).join('') + '</tr></thead><tbody>';
    rows.forEach(function (r) {
      html += '<tr>' + r.map(function (c) { return '<td>' + c + '</td>'; }).join('') + '</tr>';
    });
    html += '</tbody></table>';
    return { html: html, nextIndex: idx };
  }

  function renderMarkdownSafe(raw) {
    var codeBlocks = [];
    var mathBlocks = [];
    var text = String(raw || '');

    // Extract fenced code blocks
    text = text.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, function (_, lang, code) {
      var idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || 'code', code: code.replace(/\n$/, '') });
      return '\n@@CODEBLOCK_' + idx + '@@\n';
    });

    // Extract display math blocks $$...$$
    text = text.replace(/\$\$([\s\S]*?)\$\$/g, function (_, expr) {
      var idx = mathBlocks.length;
      mathBlocks.push(expr.trim());
      return '\n@@MATHBLOCK_' + idx + '@@\n';
    });

    var lines = text.split('\n');
    var out = [];
    var i = 0;

    while (i < lines.length) {
      var line = lines[i];
      var trimmed = line.trim();

      if (!trimmed) {
        i++;
        continue;
      }

      var codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
      if (codeMatch) {
        var blk = codeBlocks[Number(codeMatch[1])];
        var cid = 'code_' + Math.random().toString(36).slice(2, 9);
        out.push(
          '<div class="code-block-wrap">' +
          '<div class="code-block-head"><span>' + escapeHtml(blk.lang) + '</span>' +
          '<button type="button" class="btn btn-sm copy-code-btn" data-code-id="' + cid + '">Copy</button></div>' +
          '<pre><code id="' + cid + '">' + escapeHtml(blk.code) + '</code></pre></div>'
        );
        i++;
        continue;
      }

      var mathMatch = trimmed.match(/^@@MATHBLOCK_(\d+)@@$/);
      if (mathMatch) {
        out.push('<div class="math-block">' + escapeHtml(mathBlocks[Number(mathMatch[1])]) + '</div>');
        i++;
        continue;
      }

      // Markdown tables
      if (line.indexOf('|') !== -1 && i + 1 < lines.length) {
        var tableRes = parseTableBlock(lines, i);
        if (tableRes) {
          out.push(tableRes.html);
          i = tableRes.nextIndex;
          continue;
        }
      }

      // Headings
      var headingMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
      if (headingMatch) {
        var lvl = headingMatch[1].length;
        out.push('<h' + lvl + '>' + formatInlineMarkdown(escapeHtml(headingMatch[2])) + '</h' + lvl + '>');
        i++;
        continue;
      }

      // Unordered list
      if (/^[-*]\s+/.test(trimmed)) {
        var items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          items.push('<li>' + formatInlineMarkdown(escapeHtml(lines[i].trim().replace(/^[-*]\s+/, ''))) + '</li>');
          i++;
        }
        out.push('<ul>' + items.join('') + '</ul>');
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(trimmed)) {
        var oItems = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          oItems.push('<li>' + formatInlineMarkdown(escapeHtml(lines[i].trim().replace(/^\d+\.\s+/, ''))) + '</li>');
          i++;
        }
        out.push('<ol>' + oItems.join('') + '</ol>');
        continue;
      }

      // Normal paragraph
      var pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() !== '' &&
        !/^@@(CODEBLOCK|MATHBLOCK)_\d+@@$/.test(lines[i].trim()) &&
        !/^#{1,3}\s+/.test(lines[i].trim()) &&
        !/^\s*[-*]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i])
      ) {
        if (lines[i].indexOf('|') !== -1 && i + 1 < lines.length && /^\s*\|?(\s*:?-+:?\s*\|)/.test(lines[i + 1])) {
          break;
        }
        pLines.push(formatInlineMarkdown(escapeHtml(lines[i])));
        i++;
      }
      out.push('<p>' + pLines.join('<br>') + '</p>');
    }

    return out.join('');
  }

  function appendMessage(msg) {
    if (welcomePanel) welcomePanel.style.display = 'none';
    var row = document.createElement('div');
    row.className = 'msg-row ' + (msg.role === 'user' ? 'user' : 'assistant');
    row.dataset.msgId = msg.id || '';

    var bubble = document.createElement('div');
    bubble.className = 'msg-bubble md-body';
    if (msg.role === 'user') {
      bubble.innerHTML = '<p>' + escapeHtml(msg.content).replace(/\n/g, '<br>') + '</p>';
    } else {
      bubble.innerHTML = renderMarkdownSafe(msg.content);
      if (msg.citations && msg.citations.length > 0) {
        var cRow = document.createElement('div');
        cRow.className = 'citations-row';
        msg.citations.forEach(function (c) {
          var item = document.createElement('div');
          item.className = 'citation-item';
          if (c.type === 'pdf') {
            var pgLabel = c.page_label ? c.page_label : ('Page ' + c.page);
            item.innerHTML = '<strong>Source: ' + escapeHtml(c.title) + ' | ' + escapeHtml(pgLabel) + '</strong> — ' + escapeHtml(c.excerpt);
          } else {
            item.innerHTML = '<strong><a href="' + escapeHtml(c.url) + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(c.title) + '</a></strong> — ' + escapeHtml(c.excerpt);
          }
          cRow.appendChild(item);
        });
        bubble.appendChild(cRow);
      }
    }
    row.appendChild(bubble);

    var meta = document.createElement('div');
    meta.className = 'msg-meta';
    if (msg.role === 'assistant') {
      var parts = [];
      if (msg.provider_used) parts.push(msg.provider_used);
      if (msg.model_used) parts.push(msg.model_used);
      if (msg.latency_ms) parts.push(msg.latency_ms + ' ms');
      if (msg.policy_action && msg.policy_action !== 'allow' && msg.policy_action !== 'none') {
        parts.push('Policy: ' + msg.policy_action);
      }

      var infoSpan = document.createElement('span');
      infoSpan.textContent = parts.join(' · ');
      meta.appendChild(infoSpan);

      var copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'btn btn-sm';
      copyBtn.textContent = 'Copy';
      copyBtn.addEventListener('click', function () {
        navigator.clipboard.writeText(msg.content || '');
        copyBtn.textContent = 'Copied';
        setTimeout(function () { copyBtn.textContent = 'Copy'; }, 1200);
      });
      meta.appendChild(copyBtn);

      if (state.conversationId) {
        var regenBtn = document.createElement('button');
        regenBtn.type = 'button';
        regenBtn.className = 'btn btn-sm';
        regenBtn.textContent = 'Regenerate';
        regenBtn.addEventListener('click', regenerateLast);
        meta.appendChild(regenBtn);
      }
    } else if (msg.id) {
      var editBtn = document.createElement('button');
      editBtn.type = 'button';
      editBtn.className = 'btn btn-sm';
      editBtn.textContent = 'Edit';
      editBtn.addEventListener('click', function () {
        var updated = prompt('Edit and resend message:', msg.content);
        if (updated && updated.trim()) {
          editAndResend(msg.id, updated.trim());
        }
      });
      meta.appendChild(editBtn);
    }

    row.appendChild(meta);
    chatContainer.appendChild(row);
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  chatContainer.addEventListener('click', function (e) {
    if (e.target.classList.contains('copy-code-btn')) {
      var cid = e.target.getAttribute('data-code-id');
      var codeEl = document.getElementById(cid);
      if (codeEl) {
        navigator.clipboard.writeText(codeEl.textContent || '');
        e.target.textContent = 'Copied';
        setTimeout(function () { e.target.textContent = 'Copy'; }, 1200);
      }
    }
  });

  async function loadConversations() {
    var res = await window.zyntricFetch('/api/conversations');
    convListEl.innerHTML = '';
    (res.conversations || []).forEach(function (c) {
      var item = document.createElement('div');
      item.className = 'conv-item' + (c.id === state.conversationId ? ' active' : '');

      var title = document.createElement('span');
      title.className = 'conv-title';
      title.textContent = c.title;
      title.addEventListener('click', function () { openConversation(c.id); });

      var del = document.createElement('button');
      del.type = 'button';
      del.className = 'btn btn-sm';
      del.textContent = 'x';
      del.title = 'Delete conversation';
      del.addEventListener('click', async function (ev) {
        ev.stopPropagation();
        await window.zyntricFetch('/api/conversations/' + c.id, { method: 'DELETE' });
        if (state.conversationId === c.id) startNewChat();
        loadConversations();
      });

      item.appendChild(title);
      item.appendChild(del);
      convListEl.appendChild(item);
    });
  }

  async function openConversation(id) {
    var res = await window.zyntricFetch('/api/conversations/' + id);
    state.conversationId = id;
    chatContainer.innerHTML = '';
    (res.messages || []).forEach(appendMessage);
    loadConversations();
    document.getElementById('sidebar').classList.remove('open');
  }

  function startNewChat() {
    state.conversationId = null;
    chatContainer.innerHTML = '';
    if (welcomePanel) {
      welcomePanel.style.display = 'block';
      chatContainer.appendChild(welcomePanel);
    }
    loadConversations();
  }

  async function sendMessage(overrideText) {
    var text = (overrideText !== undefined ? overrideText : chatInput.value).trim();
    if (!text) return;
    if (overrideText === undefined) chatInput.value = '';

    appendMessage({ role: 'user', content: text });
    if (welcomePanel) welcomePanel.style.display = 'none';

    var streamRow = document.createElement('div');
    streamRow.className = 'msg-row assistant';
    var streamBubble = document.createElement('div');
    streamBubble.className = 'msg-bubble md-body';
    streamBubble.innerHTML = '<span style="color:var(--text-muted);">Thinking...</span>';
    streamRow.appendChild(streamBubble);
    chatContainer.appendChild(streamRow);
    chatScroll.scrollTop = chatScroll.scrollHeight;

    state.abortController = new AbortController();
    sendBtn.disabled = true;
    cancelBtn.style.display = 'inline-flex';

    var payloadBody = JSON.stringify({
      message: text,
      conversation_id: state.conversationId,
      routing_mode: modelSelector.value,
      web_search_enabled: Boolean(webCheckbox && webCheckbox.checked),
      document_ids: state.attachedDocIds,
    });

    try {
      var headers = { 'Content-Type': 'application/json' };
      if (window.ZYNTRIC_CSRF) headers['X-CSRF-Token'] = window.ZYNTRIC_CSRF;

      var resp = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: headers,
        signal: state.abortController.signal,
        body: payloadBody,
      });

      if (!resp.ok || !resp.body) {
        var fallbackRes = await window.zyntricFetch('/api/chat', {
          method: 'POST',
          signal: state.abortController.signal,
          body: payloadBody,
        });
        state.conversationId = fallbackRes.conversation_id;
        streamRow.remove();
        appendMessage(fallbackRes.assistant_message);
        loadConversations();
        return;
      }

      var reader = resp.body.getReader();
      var decoder = new TextDecoder('utf-8');
      var buffer = '';
      var streamedText = '';
      var completed = false;

      while (true) {
        var chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        var events = buffer.split('\n\n');
        buffer = events.pop() || '';

        for (var i = 0; i < events.length; i++) {
          var rawEv = events[i].trim();
          if (!rawEv) continue;
          var lines = rawEv.split('\n');
          for (var j = 0; j < lines.length; j++) {
            if (!lines[j].startsWith('data:')) continue;
            var jsonStr = lines[j].slice(5).trim();
            if (!jsonStr) continue;
            var ev = JSON.parse(jsonStr);
            if (ev.event === 'status' && !streamedText) {
              streamBubble.innerHTML = '<span style="color:var(--text-muted);">Thinking...</span>';
            } else if (ev.event === 'delta') {
              streamedText += ev.text || '';
              streamBubble.innerHTML = renderMarkdownSafe(streamedText);
              chatScroll.scrollTop = chatScroll.scrollHeight;
            } else if (ev.event === 'replace') {
              streamedText = ev.text || '';
              streamBubble.innerHTML = renderMarkdownSafe(streamedText);
              chatScroll.scrollTop = chatScroll.scrollHeight;
            } else if (ev.event === 'complete') {
              completed = true;
              state.conversationId = ev.conversation_id;
              streamRow.remove();
              appendMessage(ev.assistant_message);
              loadConversations();
            } else if (ev.event === 'error') {
              throw new Error(ev.error || 'Streaming failed');
            }
          }
        }
      }

      if (!completed && streamedText) {
        streamRow.remove();
        appendMessage({ role: 'assistant', content: streamedText });
      }
    } catch (err) {
      streamRow.remove();
      appendMessage({
        role: 'assistant',
        content: err.name === 'AbortError' ? 'Request canceled.' : 'Error: ' + err.message,
        provider_used: 'system',
        model_used: 'error',
      });
    } finally {
      state.abortController = null;
      sendBtn.disabled = false;
      cancelBtn.style.display = 'none';
    }
  }

  async function regenerateLast() {
    if (!state.conversationId) return;
    await window.zyntricFetch('/api/chat/regenerate', {
      method: 'POST',
      body: JSON.stringify({
        conversation_id: state.conversationId,
        routing_mode: modelSelector.value,
        web_search_enabled: Boolean(webCheckbox && webCheckbox.checked),
        document_ids: state.attachedDocIds,
      }),
    });
    openConversation(state.conversationId);
  }

  async function editAndResend(messageId, newText) {
    if (!state.conversationId) return;
    await window.zyntricFetch('/api/chat/edit', {
      method: 'POST',
      body: JSON.stringify({
        conversation_id: state.conversationId,
        message_id: messageId,
        message: newText,
        routing_mode: modelSelector.value,
        web_search_enabled: Boolean(webCheckbox && webCheckbox.checked),
        document_ids: state.attachedDocIds,
      }),
    });
    openConversation(state.conversationId);
  }

  async function loadDocuments() {
    var res = await window.zyntricFetch('/api/documents');
    state.docs = res.documents || [];
    renderAttachedPills();
    renderKnowledgeModal();
  }

  function renderAttachedPills() {
    attachedPills.innerHTML = '';
    state.attachedDocIds.forEach(function (id) {
      var doc = state.docs.find(function (d) { return d.id === id; });
      if (!doc) return;
      var tag = document.createElement('span');
      tag.className = 'file-tag';
      tag.innerHTML = escapeHtml(doc.name) + ' <button type="button" style="background:none;border:none;cursor:pointer;padding:0 2px;">x</button>';
      tag.querySelector('button').addEventListener('click', function () {
        state.attachedDocIds = state.attachedDocIds.filter(function (x) { return x !== id; });
        renderAttachedPills();
      });
      attachedPills.appendChild(tag);
    });
  }

  function renderKnowledgeModal() {
    var list = document.getElementById('knowledge-doc-list');
    if (!list) return;
    list.innerHTML = '';
    if (state.docs.length === 0) {
      list.innerHTML = '<div style="font-size:13px;color:var(--text-muted);">No PDFs uploaded yet.</div>';
      return;
    }
    state.docs.forEach(function (d) {
      var row = document.createElement('div');
      row.style.cssText = 'display:flex;align-items:center;justify-content:space-between;padding:6px 8px;border:1px solid var(--border);border-radius:5px;';
      row.innerHTML = '<div><div style="font-weight:500;">' + escapeHtml(d.name) + '</div><div style="font-size:12px;color:var(--text-muted);">' + d.page_count + ' pages · ' + escapeHtml(d.access_level) + '</div></div>';
      var btns = document.createElement('div');
      btns.style.cssText = 'display:flex;gap:6px;';

      var attachBtn = document.createElement('button');
      attachBtn.type = 'button';
      attachBtn.className = 'btn btn-sm';
      var isAttached = state.attachedDocIds.indexOf(d.id) !== -1;
      attachBtn.textContent = isAttached ? 'Attached' : 'Attach';
      attachBtn.addEventListener('click', function () {
        if (state.attachedDocIds.indexOf(d.id) === -1) state.attachedDocIds.push(d.id);
        else state.attachedDocIds = state.attachedDocIds.filter(function (x) { return x !== d.id; });
        renderAttachedPills();
        renderKnowledgeModal();
      });

      var delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'btn btn-sm btn-danger';
      delBtn.textContent = 'Delete';
      delBtn.addEventListener('click', async function () {
        await window.zyntricFetch('/api/documents/' + d.id, { method: 'DELETE' });
        state.attachedDocIds = state.attachedDocIds.filter(function (x) { return x !== d.id; });
        await loadDocuments();
      });

      btns.appendChild(attachBtn);
      btns.appendChild(delBtn);
      row.appendChild(btns);
      list.appendChild(row);
    });
  }

  async function uploadPdfFile(file) {
    if (!file) return;
    var statusEl = document.getElementById('upload-status');
    var setUploadStatus = function (msg, isError) {
      if (!statusEl) return;
      statusEl.style.display = 'block';
      statusEl.style.color = isError ? 'var(--danger)' : 'var(--text-muted)';
      statusEl.textContent = msg;
    };

    setUploadStatus('Uploading ' + file.name + '...', false);
    var t1 = setTimeout(function () { setUploadStatus('Extracting text from ' + file.name + '...', false); }, 250);
    var t2 = setTimeout(function () { setUploadStatus('Indexing ' + file.name + '...', false); }, 700);
    try {
      var fd = new FormData();
      fd.append('file', file);
      var res = await window.zyntricFetch('/api/documents/upload', { method: 'POST', body: fd });
      clearTimeout(t1);
      clearTimeout(t2);
      if (res.document && state.attachedDocIds.indexOf(res.document.id) === -1) {
        state.attachedDocIds.push(res.document.id);
      }
      setUploadStatus('Ready: ' + file.name, false);
      setTimeout(function () {
        if (statusEl && statusEl.textContent.indexOf('Ready:') === 0) statusEl.style.display = 'none';
      }, 2500);
      await loadDocuments();
    } catch (err) {
      clearTimeout(t1);
      clearTimeout(t2);
      setUploadStatus('Failed: ' + (err.message || 'Upload failed'), true);
    }
  }

  sendBtn.addEventListener('click', function () { sendMessage(); });
  cancelBtn.addEventListener('click', function () {
    if (state.abortController) state.abortController.abort();
  });
  chatInput.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  document.getElementById('new-chat-btn').addEventListener('click', startNewChat);
  document.getElementById('attach-pdf-btn').addEventListener('click', function () {
    document.getElementById('pdf-file-input').click();
  });
  document.getElementById('pdf-file-input').addEventListener('change', function (e) {
    if (e.target.files[0]) uploadPdfFile(e.target.files[0]);
  });

  composerBox.addEventListener('dragover', function (e) {
    e.preventDefault();
    composerBox.classList.add('drag-over');
  });
  composerBox.addEventListener('dragleave', function () {
    composerBox.classList.remove('drag-over');
  });
  composerBox.addEventListener('drop', function (e) {
    e.preventDefault();
    composerBox.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) uploadPdfFile(e.dataTransfer.files[0]);
  });

  document.getElementById('open-settings-btn').addEventListener('click', function () {
    loadDocuments();
    document.getElementById('settings-modal').classList.add('open');
  });
  document.getElementById('close-settings-btn').addEventListener('click', function () {
    document.getElementById('settings-modal').classList.remove('open');
  });
  document.getElementById('modal-upload-btn').addEventListener('click', function () {
    var f = document.getElementById('modal-pdf-input').files[0];
    if (f) uploadPdfFile(f);
  });

  document.getElementById('theme-toggle-btn').addEventListener('click', window.toggleZyntricTheme);
  document.getElementById('modal-theme-btn').addEventListener('click', window.toggleZyntricTheme);

  document.getElementById('open-sidebar-btn').addEventListener('click', function () {
    document.getElementById('sidebar').classList.add('open');
  });
  document.getElementById('close-sidebar-btn').addEventListener('click', function () {
    document.getElementById('sidebar').classList.remove('open');
  });

  loadConversations();
  loadDocuments();
})();
