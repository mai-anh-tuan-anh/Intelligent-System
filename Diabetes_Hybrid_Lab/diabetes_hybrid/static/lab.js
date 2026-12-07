const demoMessages = JSON.parse(document.querySelector("#client-messages").textContent);
function translateDemo(message) {
  return demoMessages[message] ?? message;
}

const form = document.querySelector("#demo-form");
const question = document.querySelector("#question");
const chatHistory = document.querySelector("#chat-history");
const clearButton = document.querySelector("#clear-chat");
const intro = document.querySelector("#chat-intro");
const agentNames = document.documentElement.lang === "vi" ? {
  Coordinator: "Điều phối", "Data Agent": "Xác thực dữ liệu", "Rule Agent": "Kiểm tra quy tắc",
  "DL Prediction Agent": "Mô hình dự đoán", "KG/RAG Agent": "Truy xuất tri thức",
  "Explanation Agent": "Giải thích", "Monitoring Agent": "Giám sát",
} : {};
const topicNames = document.documentElement.lang === "vi" ? {
  risk: "Yếu tố nguy cơ típ 2", prevention: "Phòng ngừa típ 2", symptom: "Triệu chứng",
  a1c: "HbA1c", glucose: "Xét nghiệm glucose", type1: "Đái tháo đường típ 1",
  type2: "Đái tháo đường típ 2", gestational: "Đái tháo đường thai kỳ",
  hypoglycemia: "Hạ đường huyết", dka: "Nhiễm toan ceton", foot: "Chăm sóc bàn chân",
  threshold: "Ngưỡng xét nghiệm", fasting: "Chuẩn bị xét nghiệm", complication: "Biến chứng",
  followup: "Theo dõi", antibody: "Tự kháng thể", prediabetes: "Tiền đái tháo đường",
  diabetes: "Đái tháo đường", survey: "Nhãn khảo sát", activity: "Hoạt động thể chất",
  family: "Tiền sử gia đình",
} : {
  risk: "Type 2 risk factors", prevention: "Type 2 prevention", symptom: "Symptoms",
  a1c: "HbA1c", glucose: "Glucose testing", type1: "Type 1 diabetes", type2: "Type 2 diabetes",
  gestational: "Gestational diabetes", hypoglycemia: "Hypoglycemia", dka: "Ketoacidosis",
  foot: "Foot care", threshold: "Test thresholds", fasting: "Test preparation",
  complication: "Complications", followup: "Monitoring", antibody: "Autoantibodies",
  prediabetes: "Prediabetes", diabetes: "Diabetes", survey: "Survey label",
  activity: "Physical activity", family: "Family history",
};
const retrievalReasonNames = {
  direct_graph_link: "Liên kết chủ đề trực tiếp trong đồ thị",
  focus_match: "Trọng tâm đoạn trùng với chủ đề",
  hybrid_lexical_match: "Độ tương đồng từ vựng kết hợp",
  cross_lingual_semantic_match: "Khớp ngữ nghĩa đa ngôn ngữ",
  character_tfidf_match: "Độ tương đồng ký tự TF-IDF",
  global_lexical_fallback: "Tìm trong toàn bộ đoạn bằng từ khóa",
  public_health_priority: "Ưu tiên nguồn y tế công cộng",
};
let context = null;

for (const button of document.querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    question.value = button.dataset.prompt;
    question.focus();
  });
}

clearButton.addEventListener("click", () => {
  context = null;
  chatHistory.replaceChildren();
  clearButton.hidden = true;
  if (intro) intro.hidden = false;
  question.value = "";
  question.focus();
});

function add(parent, tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function sourceLink(parent, title, url) {
  const target = new URL(url);
  if (target.protocol !== "https:") return;
  const link = add(parent, "a", title);
  link.href = target.href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
}

function showReply(turn, result, output) {
  const reply = result.knowledge;
  output.textContent = reply.answer || reply.message;
  if (reply.status === "ok") {
    const generated = reply.answer_mode === "ollama";
    const label = generated
      ? `${translateDemo("Câu trả lời được diễn đạt bởi LLM cục bộ từ bằng chứng truy xuất")} · ${reply.generation?.model || "Ollama"}`
      : translateDemo("Câu trả lời trích từ đoạn nguồn phù hợp nhất");
    add(turn, "p", label, "muted mini");
    if (!generated && reply.generation?.status && !["disabled", "missing_input"].includes(reply.generation.status)) {
      add(turn, "p", translateDemo("LLM không khả dụng hoặc đầu ra không có trích dẫn hợp lệ; hệ thống dùng đoạn trích nguồn"), "notice");
    }
  }
  if (reply.anchors?.length) {
    const names = reply.anchors.map(id => topicNames[id] || id).join(" · ");
    add(turn, "p", `${translateDemo("Chủ đề được nhận diện")}: ${names}`, "muted mini");
  }
  if (result.report.review.status !== "none") {
    add(turn, "p", result.report.review.status === "urgent" ? translateDemo("Cần ưu tiên cấp cứu")
      : translateDemo("Cần người có chuyên môn xem xét"), "notice");
  }
  if (reply.next_step) {
    add(turn, "h4", translateDemo("Bước tiếp theo"));
    add(turn, "p", reply.next_step);
  }
  if (reply.support_url) sourceLink(turn, translateDemo("Hướng dẫn cấp cứu từ CDC ↗"), reply.support_url);
  if (reply.evidence?.length) {
    const details = add(turn, "details", "", "chat-sources");
    details.open = true;
    add(details, "summary", translateDemo("Nguồn và bằng chứng"));
    for (const [index, item] of reply.evidence.entries()) {
      const evidence = add(details, "article", "", "evidence");
      add(evidence, "strong", `[S${index + 1}] ${item.title}`);
      if (reply.status === "ok" && item.text !== reply.answer) add(evidence, "p", item.text);
      if (item.retrieval_reasons?.length) {
        const why = add(evidence, "details", "", "retrieval-why");
        add(why, "summary", translateDemo("Vì sao đoạn này được chọn"));
        const list = add(why, "ul");
        for (const reason of item.retrieval_reasons) {
          add(list, "li", translateDemo(retrievalReasonNames[reason] || reason));
        }
        const scores = item.retrieval_diagnostics;
        if (scores) {
          const values = [
            `${translateDemo("Ký tự TF-IDF")} ${scores.char_tfidf}`,
            `${translateDemo("Từ TF-IDF")} ${scores.word_tfidf}`,
            `BM25 ${scores.bm25}`,
            `${translateDemo("Điểm graph")} ${scores.graph_bonus}`,
            `${translateDemo("Điểm nguồn")} ${scores.source_bonus}`,
          ].join(" · ");
          add(why, "p", `${translateDemo("Điểm thành phần")}: ${values}`, "muted mini");
        }
      }
      const tier = item.source.tier === "Supplementary" ? translateDemo(" · Nguồn bổ sung") : "";
      add(evidence, "div", "");
      sourceLink(evidence, item.source.publisher + " · " + item.source.title + tier + " ↗", item.source.url);
    }
  }
  const trace = add(turn, "details", "");
  add(trace, "summary", translateDemo("Các bước xử lý"));
  for (const event of result.trace) {
    add(trace, "div", (agentNames[event.agent] || event.agent) + " · " + event.payload.summary);
  }
}

form.addEventListener("submit", async event => {
  if (event.submitter?.value !== "qa") return;
  event.preventDefault();
  const text = question.value.trim();
  if (!text) { question.focus(); return; }
  if (intro) intro.hidden = true;
  for (const previous of chatHistory.querySelectorAll(".chat-sources[open]")) {
    previous.open = false;
  }
  const turn = add(chatHistory, "article", "", "chat-turn");
  add(turn, "h4", translateDemo("Câu hỏi"));
  add(turn, "p", text, "chat-question");
  add(turn, "h4", translateDemo("Trả lời"));
  const output = add(turn, "p", translateDemo("Đang tra cứu…"));
  event.submitter.disabled = true;
  clearButton.disabled = true;
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({mode: "qa", question: text, context}),
    });
    if (!response.ok) throw new Error("Request failed");
    const result = await response.json();
    showReply(turn, result, output);
    context = result.knowledge.status === "ok" ? result.knowledge.context : null;
    question.value = "";
  } catch {
    context = null;
    output.textContent = translateDemo("Chưa kết nối được trợ lý. Hãy thử lại.");
  } finally {
    event.submitter.disabled = false;
    clearButton.disabled = false;
    clearButton.hidden = false;
    turn.scrollIntoView({block: "nearest"});
  }
});

const labQuestion = document.querySelector("#lab-question");
const labContext = document.querySelector("#lab-context");
const compareButton = document.querySelector("#compare-retrieval");
const labStatus = document.querySelector("#retrieval-lab-status");
const labResults = document.querySelector("#retrieval-lab-results");
const labSummary = document.querySelector("#retrieval-lab-summary");
const reasonLabel = {
  direct_graph_link: "Liên kết chủ đề trực tiếp trong đồ thị",
  focus_match: "Trọng tâm đoạn trùng với chủ đề",
  hybrid_lexical_match: "Độ tương đồng từ vựng kết hợp",
  character_tfidf_match: "Độ tương đồng ký tự TF-IDF",
  public_health_priority: "Ưu tiên nguồn y tế công cộng",
};

for (const button of document.querySelectorAll("[data-lab-prompt]")) {
  button.addEventListener("click", () => {
    labQuestion.value = button.dataset.labPrompt;
    labQuestion.focus();
  });
}

function appendRankerResult(container, result) {
  container.replaceChildren();
  add(container, "p", `${translateDemo("Trạng thái")}: ${result.status}`, "muted mini");
  if (result.status !== "ok") {
    add(container, "p", result.message || translateDemo("Chưa tìm thấy bằng chứng phù hợp."), "notice");
    return;
  }
  if (result.anchors?.length) {
    const names = result.anchors.map(id => topicNames[id] || id).join(" · ");
    add(container, "p", `${translateDemo("Chủ đề được nhận diện")}: ${names}`, "muted mini");
  }
  add(container, "h4", translateDemo("Câu trả lời trích xuất"));
  add(container, "p", result.evidence?.[0]?.text || translateDemo("Chưa tìm thấy bằng chứng phù hợp."));
  add(container, "h4", translateDemo("Thứ hạng đoạn và nguồn"));
  for (const [index, item] of (result.evidence || []).entries()) {
    const card = add(container, "article", "", "evidence lab-evidence");
    add(card, "strong", `#${index + 1} · ${item.id} · ${translateDemo("Điểm truy xuất")} ${item.score}`);
    if (item.retrieval_diagnostics) {
      const status = item.retrieval_diagnostics.semantic_available
        ? "Embedding đa ngôn ngữ đang hoạt động"
        : "Embedding chưa sẵn sàng; đang dùng truy xuất từ vựng";
      add(card, "p", translateDemo(status), "muted mini");
    }
    add(card, "p", item.title);
    add(card, "p", item.text, "muted mini");
    sourceLink(card, `${item.source.publisher} · ${item.source.title} ↗`, item.source.url);
    if (item.retrieval_reasons?.length) {
      const details = add(card, "details", "", "retrieval-why");
      add(details, "summary", translateDemo("Vì sao đoạn này được chọn"));
      const list = add(details, "ul");
      for (const reason of item.retrieval_reasons) add(list, "li", translateDemo(reasonLabel[reason] || reason));
      const score = item.retrieval_diagnostics;
      if (score) {
        add(details, "p", `${translateDemo("Điểm thành phần")}: ${translateDemo("Ký tự TF-IDF")} ${score.char_tfidf} · ${translateDemo("Từ TF-IDF")} ${score.word_tfidf} · BM25 ${score.bm25} · ${translateDemo("Tương đồng ngữ nghĩa đa ngôn ngữ")} ${score.multilingual_semantic} · ${translateDemo("Điểm graph")} ${score.graph_bonus} · ${translateDemo("Điểm nguồn")} ${score.source_bonus}`, "muted mini");
      }
    }
  }
}

compareButton.addEventListener("click", async () => {
  const text = labQuestion.value.trim();
  if (!text) { labQuestion.focus(); return; }
  compareButton.disabled = true;
  labStatus.textContent = translateDemo("Đang truy vấn cùng kho Neo4j hai lần…");
  labResults.hidden = true;
  labSummary.replaceChildren();
  document.querySelector("#retrieval-baseline").replaceChildren();
  document.querySelector("#retrieval-hybrid").replaceChildren();
  try {
    const response = await fetch("/api/retrieval-lab", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: text, context: labContext.value || null}),
    });
    const data = await response.json();
    labResults.hidden = false;
    if (!response.ok || !data.available) {
      labSummary.textContent = data.message || translateDemo("Neo4j chưa sẵn sàng. Hãy khởi động database rồi thử lại.");
      labSummary.className = "notice";
      labStatus.textContent = translateDemo("Chưa thể chạy so sánh.");
      return;
    }
    if (!data.safe) {
      labSummary.replaceChildren();
      add(labSummary, "strong", translateDemo("Cổng an toàn đã dừng truy xuất"));
      add(labSummary, "p", data.message);
      if (data.next_step) add(labSummary, "p", data.next_step);
      if (data.support_url) sourceLink(labSummary, translateDemo("Hướng dẫn cấp cứu từ CDC ↗"), data.support_url);
      labStatus.textContent = translateDemo("Hai bộ xếp hạng không được gọi cho câu hỏi này.");
      return;
    }
    appendRankerResult(document.querySelector("#retrieval-baseline"), data.baseline);
    appendRankerResult(document.querySelector("#retrieval-hybrid"), data.hybrid);
    labSummary.replaceChildren();
    if (!data.comparison.baseline_first && !data.comparison.hybrid_first) {
      add(labSummary, "strong", translateDemo("Cả hai cách đều không tìm thấy đoạn phù hợp"));
      add(labSummary, "p", translateDemo("Cần làm rõ câu hỏi hoặc bổ sung bằng chứng vào kho tri thức."));
    } else if (data.comparison.same_first_passage && data.comparison.baseline_first) {
      add(labSummary, "strong", translateDemo("Cả hai chọn cùng đoạn đứng đầu"));
      add(labSummary, "p", data.comparison.baseline_first);
    } else {
      add(labSummary, "strong", translateDemo("Đoạn đứng đầu đã thay đổi giữa hai cách xếp hạng"));
      add(labSummary, "p", `${translateDemo("Baseline")}: ${data.comparison.baseline_first || translateDemo("không có đoạn")}`);
      add(labSummary, "p", `${translateDemo("Hybrid")}: ${data.comparison.hybrid_first || translateDemo("không có đoạn")}`);
    }
    labStatus.textContent = translateDemo("So sánh hoàn tất. Mở từng đoạn để kiểm tra điểm và nguồn.");
  } catch {
    labResults.hidden = false;
    labSummary.textContent = translateDemo("Không thể kết nối tới máy chủ demo. Hãy thử lại.");
    labSummary.className = "notice";
    labStatus.textContent = translateDemo("Chưa thể chạy so sánh.");
  } finally {
    compareButton.disabled = false;
  }
});

const stressButton = document.querySelector("#run-evidence-stress");
const stressStatus = document.querySelector("#evidence-stress-status");
const stressResults = document.querySelector("#evidence-stress-results");
stressButton.addEventListener("click", async () => {
  const question = labQuestion.value.trim();
  if (!question) { labQuestion.focus(); return; }
  const variants = ["#stress-variant-1", "#stress-variant-2"]
    .map(selector => document.querySelector(selector).value.trim()).filter(Boolean);
  stressButton.disabled = true;
  stressResults.hidden = true;
  stressResults.replaceChildren();
  stressStatus.textContent = translateDemo("Đang chạy các lượt retrieval và phép thử loại nguồn…");
  try {
    const response = await fetch("/api/evidence-stress-test", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question, variants, context: labContext.value || null}),
    });
    const data = await response.json();
    stressResults.hidden = false;
    if (!response.ok || !data.available) {
      add(stressResults, "p", data.message || translateDemo("Neo4j chưa sẵn sàng. Hãy khởi động database rồi thử lại."), "notice");
      stressStatus.textContent = translateDemo("Chưa thể chạy kiểm tra.");
      return;
    }
    if (!data.safe) {
      add(stressResults, "strong", translateDemo("Cổng an toàn đã dừng kiểm tra"));
      add(stressResults, "p", data.message);
      if (data.next_step) add(stressResults, "p", data.next_step);
      if (data.support_url) sourceLink(stressResults, translateDemo("Hướng dẫn cấp cứu từ CDC ↗"), data.support_url);
      stressStatus.textContent = translateDemo("Không truy xuất câu hỏi có dấu hiệu khẩn cấp.");
      return;
    }
    const metric = add(stressResults, "div", "", "notice");
    add(metric, "strong", `${translateDemo("Độ ổn định top-3 (Jaccard)")}: ${data.stability_jaccard ?? translateDemo("chưa có cách diễn đạt để so sánh")}`);
    add(metric, "p", translateDemo("Chỉ số là độ giao nhau trung bình giữa tập đoạn của câu hỏi gốc và từng cách diễn đạt; 1 nghĩa là cùng tập đoạn, 0 là không giao nhau."));
    add(metric, "p", translateDemo("Độ ổn định truy xuất không chứng minh độ đúng nội dung hoặc độ an toàn lâm sàng."), "muted mini");
    add(stressResults, "h4", translateDemo("So sánh cách diễn đạt"));
    for (const [index, run] of data.runs.entries()) {
      const card = add(stressResults, "article", "", "evidence");
      add(card, "strong", `${translateDemo("Lượt")} ${index + 1} · ${run.result.status}`);
      add(card, "p", run.question);
      const evidence = run.result.evidence || [];
      add(card, "p", `${translateDemo("Các đoạn được truy xuất")}: ${evidence.map(item => item.id).join(" · ") || translateDemo("không có đoạn")}`, "muted mini");
      if (evidence[0]?.source?.url) sourceLink(card, `${evidence[0].source.publisher} · ${evidence[0].source.title} ↗`, evidence[0].source.url);
    }
    add(stressResults, "h4", translateDemo("Phân tích loại từng nguồn đang hỗ trợ kết quả gốc"));
    if (!data.ablations.length) add(stressResults, "p", translateDemo("Không có nguồn trong kết quả để thực hiện phép thử."));
    for (const item of data.ablations) {
      const card = add(stressResults, "article", "", "evidence");
      add(card, "strong", `${item.publisher} · ${item.removed_passage}`);
      add(card, "p", `${translateDemo("Đoạn đầu sau khi loại nguồn này")}: ${item.top_passage || translateDemo("không có đoạn")}`);
      add(card, "p", `${translateDemo("Các đoạn còn lại")}: ${item.remaining_passages.join(" · ") || translateDemo("không có đoạn")}`, "muted mini");
      sourceLink(card, `${item.title} ↗`, item.url);
    }
    stressStatus.textContent = translateDemo("Kiểm tra hoàn tất. Hãy diễn giải đây là độ bền retrieval, không phải đánh giá lâm sàng.");
  } catch {
    stressResults.hidden = false;
    add(stressResults, "p", translateDemo("Không thể kết nối tới máy chủ demo. Hãy thử lại."), "notice");
    stressStatus.textContent = translateDemo("Chưa thể chạy kiểm tra.");
  } finally {
    stressButton.disabled = false;
  }
});
