"use strict";

(function () {
  const REASON_LABELS = {
    KHONG_PARSE_DUOC: "không đọc được phản hồi LLM",
    TRUNG_CAU_HOI: "trùng câu hỏi đã có",
    DAP_AN_KHONG_NHAT_QUAN: "đáp án kiểm tra độc lập không khớp",
    SAI_DANG_BAI: "không khớp dạng bài đích",
  };

  const state = {
    catalog: null,
    lastResult: null,
    lastMode: null,
    activeMode: "existing",
    timers: {},
  };

  function el(id) {
    return document.getElementById(id);
  }

  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function formatScore(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) {
      return "-";
    }
    return number.toFixed(4);
  }

  function showError(message) {
    const alert = el("result-alert");
    alert.textContent = message;
    alert.hidden = false;
  }

  function clearError() {
    const alert = el("result-alert");
    alert.textContent = "";
    alert.hidden = true;
  }

  function setOptions(select, options, selectedValue) {
    clearNode(select);
    options.forEach(function (option) {
      const node = document.createElement("option");
      node.value = option.value;
      node.textContent = option.label;
      select.appendChild(node);
    });
    const values = options.map(function (option) {
      return option.value;
    });
    select.value = values.includes(selectedValue) ? selectedValue : "";
  }

  function currentLevel() {
    return Number(el("level").value);
  }

  function eligibleTopics(level) {
    if (!state.catalog) {
      return [];
    }
    return state.catalog.topics.filter(function (topic) {
      return topic.grades.includes(level);
    });
  }

  function refreshTopicOptions() {
    const select = el("topic");
    const level = currentLevel();
    const current = select.value;
    const topics = eligibleTopics(level);
    const options = [{ value: "", label: "Tất cả chủ đề" }].concat(
      topics.map(function (topic) {
        return { value: topic.topic_id, label: topic.name };
      }),
    );
    setOptions(select, options, current);
    refreshTypeOptions();
  }

  function refreshTypeOptions() {
    const level = currentLevel();
    const topicId = el("topic").value;
    const select = el("problem-type");
    const current = select.value;
    let types = [];
    eligibleTopics(level).forEach(function (topic) {
      if (topicId && topic.topic_id !== topicId) {
        return;
      }
      topic.problem_types.forEach(function (item) {
        if (item.grades.includes(level)) {
          types.push(item);
        }
      });
    });
    const options = [{ value: "", label: "Tất cả dạng bài" }].concat(
      types.map(function (item) {
        return {
          value: item.problem_type_id,
          label: `${item.name} (${item.problem_type_id})`,
        };
      }),
    );
    setOptions(select, options, current);
  }

  function loadCatalog() {
    return fetch("/api/catalog")
      .then(function (response) {
        if (!response.ok) {
          throw new Error("Lỗi HTTP " + response.status);
        }
        return response.json();
      })
      .then(function (catalog) {
        state.catalog = catalog;
        const levelSelect = el("level");
        clearNode(levelSelect);
        catalog.levels.forEach(function (grade) {
          const option = document.createElement("option");
          option.value = String(grade);
          option.textContent = "Lớp " + grade;
          levelSelect.appendChild(option);
        });
        if (catalog.levels.includes(8)) {
          levelSelect.value = "8";
        } else if (catalog.levels.length) {
          levelSelect.value = String(catalog.levels[0]);
        }
        const difficultySelect = el("difficulty");
        clearNode(difficultySelect);
        catalog.difficulties.forEach(function (item) {
          const option = document.createElement("option");
          option.value = item;
          option.textContent = item;
          difficultySelect.appendChild(option);
        });
        if (catalog.difficulties.includes("THONG_HIEU")) {
          difficultySelect.value = "THONG_HIEU";
        }
        const countInput = el("count");
        countInput.min = String(catalog.min_count);
        countInput.max = String(catalog.max_count);
        refreshTopicOptions();
      })
      .catch(function (error) {
        showError("Không tải được danh mục: " + error.message);
      });
  }

  function switchMode(mode) {
    state.activeMode = mode;
    ["existing", "generate"].forEach(function (item) {
      const active = item === mode;
      el("tab-" + item).classList.toggle("is-active", active);
      el("tab-" + item).setAttribute("aria-selected", active ? "true" : "false");
      el("form-" + item).hidden = !active;
    });
    clearError();
  }

  function startTimer(mode) {
    const label = el("elapsed-" + mode);
    const started = Date.now();
    label.textContent = "Đang xử lý… 0s";
    stopTimer(mode, false);
    state.timers[mode] = window.setInterval(function () {
      const seconds = Math.floor((Date.now() - started) / 1000);
      label.textContent = `Đang xử lý… ${seconds}s`;
    }, 250);
  }

  function stopTimer(mode, reset) {
    if (state.timers[mode]) {
      window.clearInterval(state.timers[mode]);
      delete state.timers[mode];
    }
    if (reset) {
      el("elapsed-" + mode).textContent = "Đang xử lý…";
    }
  }

  function runRequest(mode, payload, submitId, loadingId) {
    const url = mode === "existing" ? "/api/distractors" : "/api/generate";
    const button = el(submitId);
    const loading = el(loadingId);
    clearError();
    button.disabled = true;
    loading.hidden = false;
    startTimer(mode);
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
      .then(function (response) {
        return response
          .json()
          .catch(function () {
            return null;
          })
          .then(function (body) {
            if (!response.ok) {
              const message =
                body && body.error && body.error.message
                  ? body.error.message
                  : "Lỗi HTTP " + response.status;
              throw new Error(message);
            }
            return body;
          });
      })
      .then(function (body) {
        state.lastResult = body;
        state.lastMode = mode;
        renderResult();
      })
      .catch(function (error) {
        const message =
          error && error.message ? error.message : "Không kết nối được máy chủ.";
        showError(message);
      })
      .finally(function () {
        stopTimer(mode, true);
        loading.hidden = true;
        button.disabled = false;
      });
  }

  function addSection(container, title) {
    container.appendChild(make("h2", "section-title", title));
  }

  function renderDistractorSection(ranked, rejected) {
    const wrap = document.createDocumentFragment();

    addSection(wrap, `Đáp án nhiễu được chấp nhận (${ranked.length})`);
    if (!ranked.length) {
      wrap.appendChild(make("p", "muted", "Không có đáp án nhiễu nào được chấp nhận."));
    } else {
      const tableWrap = make("div", "table-wrap");
      const table = document.createElement("table");
      const headRow = document.createElement("tr");
      ["Hạng", "Đáp án nhiễu", "Mã lỗi", "Điểm", "Bước sai"].forEach(function (title) {
        headRow.appendChild(make("th", null, title));
      });
      const thead = document.createElement("thead");
      thead.appendChild(headRow);
      table.appendChild(thead);
      const tbody = document.createElement("tbody");
      ranked.forEach(function (item) {
        const row = document.createElement("tr");
        row.appendChild(make("td", null, item.rank));
        row.appendChild(make("td", null, item.final_answer));
        row.appendChild(make("td", null, item.error_id));
        row.appendChild(
          make("td", null, `${formatScore(item.score1)} / ${formatScore(item.score2)}`),
        );
        const stepCell = document.createElement("td");
        stepCell.appendChild(
          make("div", null, `${item.correct_step} → ${item.wrong_step}`),
        );
        const details = document.createElement("details");
        details.appendChild(make("summary", null, "Các bước"));
        const list = document.createElement("ol");
        (item.steps || []).forEach(function (step) {
          list.appendChild(make("li", null, step));
        });
        details.appendChild(list);
        stepCell.appendChild(details);
        row.appendChild(stepCell);
        tbody.appendChild(row);
      });
      table.appendChild(tbody);
      tableWrap.appendChild(table);
      wrap.appendChild(tableWrap);
    }

    addSection(wrap, `Nhánh bị loại (${rejected.length})`);
    if (!rejected.length) {
      wrap.appendChild(make("p", "muted", "Không có nhánh bị loại."));
    } else {
      const tableWrap = make("div", "table-wrap");
      const table = document.createElement("table");
      const thead = document.createElement("thead");
      const headRow = document.createElement("tr");
      ["Đáp án", "Mã lỗi", "Lý do"].forEach(function (title) {
        headRow.appendChild(make("th", null, title));
      });
      thead.appendChild(headRow);
      table.appendChild(thead);
      const tbody = document.createElement("tbody");
      rejected.forEach(function (item) {
        const row = document.createElement("tr");
        row.appendChild(make("td", null, item.final_answer));
        row.appendChild(make("td", null, item.error_id));
        row.appendChild(make("td", null, item.reason));
        tbody.appendChild(row);
      });
      table.appendChild(tbody);
      tableWrap.appendChild(table);
      wrap.appendChild(tableWrap);
    }
    return wrap;
  }

  function renderExisting(result) {
    const body = el("result-body");
    el("result-summary").textContent =
      `Dạng bài: ${result.problem_type_id} · ` +
      `${(result.ranked || []).length} đáp án nhiễu · ` +
      `${(result.rejected || []).length} bị loại`;
    body.appendChild(renderDistractorSection(result.ranked || [], result.rejected || []));
  }

  function renderQuestionCard(question, index) {
    const card = make("article", "question-card");
    card.appendChild(make("h3", null, `Câu ${index + 1}`));

    const badges = make("div", "badge-row");
    const verification = question.verification || {};
    [
      question.data_source,
      question.problem_type_id,
      question.topic_id,
      `Lớp ${question.level}`,
      question.difficulty,
    ].forEach(function (value) {
      if (value) {
        badges.appendChild(make("span", "badge", value));
      }
    });
    card.appendChild(badges);

    card.appendChild(make("p", null, question.question));
    const answerLine = make("p", null, `Đáp án: ${question.answer}`);
    answerLine.className = "muted";
    card.appendChild(answerLine);

    const list = document.createElement("ol");
    list.className = "steps-list";
    (question.solution || []).forEach(function (step) {
      list.appendChild(make("li", null, step));
    });
    card.appendChild(list);

    card.appendChild(
      make(
        "p",
        "muted",
        `Kiểm tra: answer_check=${verification.answer_check ?? "-"} · ` +
          `type_rank=${verification.type_rank ?? "-"} · ` +
          `attempts=${verification.attempts ?? "-"}`,
      ),
    );
    card.appendChild(
      renderDistractorSection(question.ranked || [], question.rejected || []),
    );
    return card;
  }

  function renderFailed(failed) {
    const section = document.createDocumentFragment();
    if (!failed.length) {
      return section;
    }
    addSection(section, `Câu hỏng (${failed.length})`);
    const tableWrap = make("div", "table-wrap");
    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    ["Dạng bài", "Lý do", "Số lần thử"].forEach(function (title) {
      headRow.appendChild(make("th", null, title));
    });
    thead.appendChild(headRow);
    table.appendChild(thead);
    const tbody = document.createElement("tbody");
    failed.forEach(function (item) {
      const row = document.createElement("tr");
      row.appendChild(make("td", null, item.problem_type_id));
      const reasonText = REASON_LABELS[item.reason]
        ? `${item.reason}: ${REASON_LABELS[item.reason]}`
        : item.reason;
      row.appendChild(make("td", null, reasonText));
      row.appendChild(make("td", null, item.attempts));
      tbody.appendChild(row);
    });
    table.appendChild(tbody);
    tableWrap.appendChild(table);
    section.appendChild(tableWrap);
    return section;
  }

  function renderGenerate(result) {
    const body = el("result-body");
    const questions = result.questions || [];
    const failed = result.failed || [];
    el("result-summary").textContent =
      `Lớp ${result.level} · ${questions.length} câu đạt · ` +
      `${failed.length} câu hỏng`;
    questions.forEach(function (question, index) {
      body.appendChild(renderQuestionCard(question, index));
    });
    if (!questions.length) {
      body.appendChild(make("p", "muted", "Không có câu hỏi nào đạt kiểm tra."));
    }
    body.appendChild(renderFailed(failed));
  }

  function renderResult() {
    el("empty-state").hidden = true;
    el("result").hidden = false;
    clearNode(el("result-body"));
    if (state.lastMode === "existing") {
      renderExisting(state.lastResult);
    } else {
      renderGenerate(state.lastResult);
    }
    el("raw-json").textContent = JSON.stringify(state.lastResult, null, 2);
    el("copy-json").disabled = state.lastResult === null;
    el("download-json").disabled = state.lastResult === null;
  }

  function resultText() {
    return JSON.stringify(state.lastResult, null, 2);
  }

  function copyJson() {
    if (state.lastResult === null) {
      return;
    }
    const button = el("copy-json");
    if (!navigator.clipboard || !navigator.clipboard.writeText) {
      showError("Trình duyệt không hỗ trợ sao chép tự động.");
      return;
    }
    navigator.clipboard
      .writeText(resultText())
      .then(function () {
        button.textContent = "Đã sao chép JSON.";
        window.setTimeout(function () {
          button.textContent = "Sao chép JSON";
        }, 1500);
      })
      .catch(function () {
        showError("Không sao chép được JSON.");
      });
  }

  function downloadJson() {
    if (state.lastResult === null) {
      return;
    }
    const blob = new Blob([resultText()], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download =
      state.lastMode === "existing"
        ? "mathdistract-input.json"
        : "mathdistract-generate.json";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  function submitExisting(event) {
    event.preventDefault();
    const solution = el("solution")
      .value.split(/\r?\n/)
      .map(function (line) {
        return line.trim();
      })
      .filter(Boolean);
    const payload = {
      question: el("question").value,
      solution: solution,
      answer: el("answer").value,
    };
    runRequest("existing", payload, "submit-existing", "loading-existing");
  }

  function submitGenerate(event) {
    event.preventDefault();
    const payload = {
      level: Number(el("level").value),
      count: Number(el("count").value),
      difficulty: el("difficulty").value,
    };
    const topicId = el("topic").value;
    if (topicId) {
      payload.topic_id = topicId;
    }
    const problemTypeId = el("problem-type").value;
    if (problemTypeId) {
      payload.problem_type_id = problemTypeId;
    }
    const seedValue = el("seed").value;
    if (seedValue !== "") {
      payload.seed = Number(seedValue);
    }
    runRequest("generate", payload, "submit-generate", "loading-generate");
  }

  function init() {
    el("tab-existing").addEventListener("click", function () {
      switchMode("existing");
    });
    el("tab-generate").addEventListener("click", function () {
      switchMode("generate");
    });
    el("level").addEventListener("change", refreshTopicOptions);
    el("topic").addEventListener("change", refreshTypeOptions);
    el("form-existing").addEventListener("submit", submitExisting);
    el("form-generate").addEventListener("submit", submitGenerate);
    el("copy-json").addEventListener("click", copyJson);
    el("download-json").addEventListener("click", downloadJson);
    loadCatalog();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
