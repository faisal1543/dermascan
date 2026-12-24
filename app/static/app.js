// DermaScan review screen (DERM-16). Talks to the API in contract C3. No framework.
"use strict";

const MEANING = {
  urgent: "Suspected cancer pathway referral (NICE NG12)",
  routine: "Non-urgent dermatology referral",
  monitor: "GP follow-up",
  cannot_assess: "Cannot assess this image. Refer for specialist review.",
};
// Why an image could not be assessed (C1 ood_reason, DERM-28). Plain words for the GP.
const CANNOT_REASON = {
  blurry: "The image looks blurred or out of focus. Retake it with the dermatoscope in focus, or refer.",
  out_of_scope: "This does not look like a dermoscopic image of a skin lesion. DermaScan only assesses dermoscopic images.",
  model_error: "The model failed on this image, so there is no result. This says nothing about the lesion.",
};
// A referral while the heatmap explains a benign class: say where the recommendation really comes from (R12).
// Neutral on purpose: the reason can be cancer evidence (R1-R4, F2-F4) or high uncertainty alone (F1), and the
// rules that fired are listed under "Why" (Maged's review of #32).
function heatmapCaveat(heatClass, urgency) {
  const malignant = ["mel", "bcc", "akiec"];
  if ((urgency === "urgent" || urgency === "routine") && !malignant.includes(heatClass)) {
    return " This recommendation comes from the probabilities and rules listed under Why, not from this " +
      "heatmap, which shows the evidence for a benign class.";
  }
  return "";
}

// The level a rule argues for: every rule text ends with it ("... THEN routine", "... at least urgent").
function ruleLevel(rule) {
  const last = String(rule.text || "").trim().split(/\s+/).pop();
  return ["monitor", "routine", "urgent"].includes(last) ? last : "";
}
// The evidence part of an explanation, without its advice: "Some melanoma evidence: specialist review
// recommended." -> "Some melanoma evidence". Used when the advice is not the result.
function evidenceOnly(explanation) {
  return String(explanation || "").split(":")[0].replace(/\.$/, "");
}
// Several rules can fire at once and argue for different levels. Only those that match the result are its
// reasons; the others are listed apart, without their advice, so the screen never tells the clinician two things.
function splitReasons(urgency, firedRules) {
  const active = firedRules.filter((rule) => !(rule.kind === "floor" && !rule.applied));
  if (urgency === "cannot_assess") return { reasons: active.map((r) => r.explanation), others: [] };
  const matches = (rule) => ruleLevel(rule) === urgency || ruleLevel(rule) === "";
  const reasons = active.filter(matches).map((r) => r.explanation);
  if (!reasons.length) {
    reasons.push(`The evidence was mixed. Combined, it falls in the "${urgency}" range.`);
  }
  return { reasons, others: [...new Set(active.filter((r) => !matches(r)).map((r) => evidenceOnly(r.explanation)))] };
}
// Age and body site can only raise the recommendation, so a blank one can hide a reason to refer (audit N3).
function contextNote(inputs, urgency) {
  if (urgency === "cannot_assess" || !inputs) return "";
  const missing = [];
  if (inputs.age === null || inputs.age === undefined) missing.push("age");
  if (!inputs.site || inputs.site === "unknown") missing.push("body site");
  if (!missing.length || urgency === "urgent") return "";
  const what = missing.join(" and ");
  return `${what[0].toUpperCase()}${what.slice(1)} not given, so this recommendation may be less urgent than it should be. ` +
    "If you can find out, add it and assess the image again.";
}

const CLASS_NAMES = {
  akiec: "Actinic keratosis / intraepidermal carcinoma", bcc: "Basal cell carcinoma", bkl: "Benign keratosis",
  df: "Dermatofibroma", mel: "Melanoma", nv: "Melanocytic nevus", vasc: "Vascular lesion",
};

const $ = (id) => document.getElementById(id);
let reviewer = "";
let current = null; // last /api/assess response
let submitted = null; // what that response is for: { url, name, age, site }
let decided = true; // false while the case on screen has no saved decision
let busy = false; // an assessment is running

// --- reviewer ID (kept for this browser tab only) -----------------------------------
function loadReviewer() {
  try { return sessionStorage.getItem("dermascan.reviewer") || ""; } catch (e) { return ""; }
}
function saveReviewer(id) {
  try { sessionStorage.setItem("dermascan.reviewer", id); } catch (e) { /* storage blocked: keep in memory */ }
}
function showReviewer() {
  const known = reviewer !== "";
  $("step-reviewer").hidden = known;
  $("reviewer-bar").hidden = !known;
  $("step-upload").hidden = !known;
  $("reviewer-name").textContent = reviewer;
}
$("reviewer-form").addEventListener("submit", (e) => {
  e.preventDefault();
  reviewer = $("reviewer-input").value.trim();
  if (!reviewer) return;
  saveReviewer(reviewer);
  showReviewer();
});
$("change-reviewer").addEventListener("click", () => {
  if (busy) return;
  askBeforeLeaving(() => {
    reviewer = "";
    $("reviewer-input").value = "";
    resetCase();
    showReviewer();
  });
});

// --- helpers -------------------------------------------------------------------------
function showError(el, message) { el.textContent = message; el.hidden = !message; }

async function callApi(url, options) {
  let res;
  try { res = await fetch(url, options); } catch (e) { throw new Error("Cannot reach the DermaScan server."); }
  let body = null;
  try { body = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok) {
    const err = new Error((body && body.message) || `Request failed (${res.status})`);
    err.code = body && body.error;
    throw err;
  }
  return body;
}

// Uncertainty term from the reasoning layer (C2) when it reports one; until then the same
// low / medium / high breakpoints as the rule file, so the screen and the rules agree.
function uncertaintyLevel(c1, c2) {
  const term = c2.inputs && c2.inputs.uncertainty_term;
  if (term) return term;
  const unc = c1.entropy;
  return unc >= 0.55 ? "high" : unc >= 0.3 ? "medium" : "low";
}

// --- upload and assess ---------------------------------------------------------------
let previewUrl = null;
function setPreview(file) {
  const img = $("preview");
  if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; } // free the old image
  if (!file) { img.removeAttribute("src"); img.hidden = true; return; }
  previewUrl = URL.createObjectURL(file);
  img.src = previewUrl;
  img.hidden = false;
}
$("image").addEventListener("change", () => { setPreview($("image").files[0]); checkStale(); });
$("age").addEventListener("input", checkStale);
$("site").addEventListener("change", checkStale);

// The result stays on screen while the next case is typed in: say which case it belongs to (audit N11).
function checkStale() {
  const note = $("stale-note");
  const changed = current && ($("image").files[0] !== submitted.file || $("age").value !== submitted.age ||
    $("site").value !== submitted.site);
  note.hidden = !changed;
  note.textContent = changed
    ? `The form above has changed. This result is still for ${submitted.name}; it does not use the new details.` : "";
}

// While an assessment runs nothing that describes the case can be changed.
function setBusy(on) {
  busy = on;
  $("assess-fields").disabled = on;
  $("change-reviewer").disabled = on;
  $("assess-button").textContent = on ? "Assessing..." : "Assess";
  if (on) $("announce").textContent = "Assessing the image.";
}

$("assess-form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (!busy) askBeforeLeaving(assess);
});

// O3: every recommendation is confirmed or overridden, so ask before a case is left without a decision.
let afterLeaving = null;
function askBeforeLeaving(next) {
  if (!current || decided) return next();
  afterLeaving = next;
  $("open-case").hidden = false;
  $("open-case").scrollIntoView({ block: "nearest" });
}
$("go-decide").addEventListener("click", () => {
  $("open-case").hidden = true;
  $("result-title").focus();
});
$("leave-open").addEventListener("click", () => { $("open-case").hidden = true; afterLeaving(); });

async function assess() {
  showError($("assess-error"), "");
  const file = $("image").files[0];
  if (!file) return showError($("assess-error"), "Choose an image first.");
  if (file.size > 10 * 1024 * 1024) return showError($("assess-error"), "Image is over 10 MB.");
  const form = new FormData();
  form.append("image", file);
  if ($("age").value !== "") form.append("age", $("age").value);
  if ($("site").value !== "") form.append("site", $("site").value);
  form.append("clinician", reviewer);
  const sent = { file, name: file.name, age: $("age").value, site: $("site").value, url: URL.createObjectURL(file) };
  setBusy(true);
  $("step-result").hidden = true; // no old result, and no decision on it, while the new one is on its way
  try {
    const result = await callApi("/api/assess", { method: "POST", body: form });
    if (submitted) URL.revokeObjectURL(submitted.url);
    current = result;
    submitted = sent;
    decided = false;
    setBusy(false);
    showResult(current);
  } catch (err) {
    URL.revokeObjectURL(sent.url);
    $("step-result").hidden = !current;
    $("announce").textContent = ""; // the error text is announced by its own alert
    checkStale();
    // A file that cannot be decoded is never assessed: say so in the same words as cannot_assess.
    showError($("assess-error"), err.code === "invalid_image"
      ? `Cannot assess this file: ${err.message}. Check the file and upload it again, or refer for specialist review.`
      : err.message);
  } finally {
    setBusy(false);
  }
}

function fillList(list, texts) {
  list.replaceChildren(...texts.map((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    return li;
  }));
}

function showResult(r) {
  const { c1, c2 } = r;
  $("step-result").hidden = false;
  $("mock-note").hidden = !String(c1.model_version || "").startsWith("mock-");
  const badge = $("urgency-badge");
  badge.className = `badge ${c2.urgency}`;
  badge.textContent = c2.urgency.replace("_", " ");
  $("urgency-meaning").textContent = MEANING[c2.urgency] || "";
  $("score-line").textContent = c2.score === null ? "" : `Urgency score ${c2.score} out of 100`;
  const cannot = c2.urgency === "cannot_assess";
  $("cannot-note").hidden = !cannot;
  $("cannot-note").textContent = cannot
    ? (CANNOT_REASON[c1.ood_reason] || "The image is outside what the model was trained on.") +
      " Use your own judgement, or refer for specialist review."
    : "";
  $("result-image").src = submitted.url; // the image that was sent, not whatever the form holds now
  $("case-line").textContent = `For ${submitted.name} · ` +
    `age ${submitted.age === "" ? "not given" : submitted.age} · body site ${submitted.site || "not given"}`;
  const missing = contextNote(c2.inputs, c2.urgency);
  $("context-note").hidden = !missing;
  $("context-note").textContent = missing;

  // Plain-language reasons for the GP; rule codes and strengths go in "Model output" below.
  const { reasons, others } = splitReasons(c2.urgency, c2.fired_rules);
  fillList($("reasons"), reasons);
  fillList($("weaker-reasons"), others);
  $("weaker").hidden = !others.length;
  $("weaker-title").textContent = `Also seen. This did not change the result from "${c2.urgency.replace("_", " ")}":`;
  const ruleList = $("rule-details");
  ruleList.replaceChildren();
  c2.fired_rules.forEach((rule) => {
    const li = document.createElement("li");
    const strength = typeof rule.strength === "number" ? rule.strength.toFixed(1) : rule.strength;
    li.textContent = `${rule.id} (${rule.kind}${rule.kind === "floor" && !rule.applied ? ", not applied" : ""}): strength ${strength}`;
    ruleList.appendChild(li);
  });

  // No class label or probability is shown for an image that failed the out-of-scope check
  // (proposal Section 3: the check runs "before any label is shown").
  $("uncertainty-line").textContent = cannot
    ? "No class probabilities are shown for an image that could not be assessed."
    : `Uncertainty: ${uncertaintyLevel(c1, c2)} (normalised entropy ${c1.entropy}).`;
  const table = $("probs-table");
  table.replaceChildren();
  table.hidden = cannot;
  if (!cannot) Object.entries(c1.probs).sort((a, b) => b[1] - a[1]).forEach(([cls, p]) => {
    const tr = table.insertRow();
    tr.insertCell().textContent = CLASS_NAMES[cls] || cls;
    const barCell = tr.insertCell();
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.width = `${Math.round(p * 100)}%`;
    barCell.appendChild(bar);
    tr.insertCell().textContent = `${(p * 100).toFixed(1)}%`;
  });
  // Grad-CAM next to the image (DERM-28). Not shown for cannot_assess: a heatmap would suggest a reading.
  const showHeat = Boolean(c1.heatmap_png_b64) && !cannot;
  $("heatmap-figure").hidden = !showHeat;
  if (showHeat) {
    // The class the heatmap explains: from C1 when given (R12), else the top displayed class.
    const top = c1.heatmap_class || Object.entries(c1.probs).sort((a, b) => b[1] - a[1])[0][0];
    $("heatmap").src = `data:image/png;base64,${c1.heatmap_png_b64}`;
    $("heatmap-note").textContent = `Where the model looked for ${CLASS_NAMES[top] || top}. ` +
      `Red = most weight. ${c1.heatmap_source ? `From ${c1.heatmap_source}.` : ""}` +
      heatmapCaveat(top, c2.urgency);
  }
  $("versions").textContent = `Model ${c1.model_version} · Rules ${c2.rules_version} · Case ${r.case_id}`;

  // decision: pre-select the recommendation; cannot_assess has none
  document.querySelectorAll("input[name=final]").forEach((el) => {
    el.checked = el.value === c2.urgency;
    el.disabled = false;
  });
  $("reason").value = "";
  $("reason").disabled = false;
  $("decision-form").querySelector("button").disabled = false;
  showError($("decision-error"), "");
  $("saved").hidden = true;
  $("new-case").hidden = true;
  updateReasonHint();
  checkStale();
  $("announce").textContent = `Result: ${c2.urgency.replace("_", " ")}. ${MEANING[c2.urgency] || ""}`;
  $("result-title").focus({ preventScroll: true }); // keyboard and screen-reader users land on the result
  $("step-result").scrollIntoView({ behavior: "smooth" });
}

// --- decision ------------------------------------------------------------------------
function chosen() {
  const el = document.querySelector("input[name=final]:checked");
  return el ? el.value : "";
}
function reasonRequired() {
  return current && chosen() !== current.c2.urgency; // always true for cannot_assess
}
function updateReasonHint() {
  const required = reasonRequired();
  $("reason-label").textContent = required ? "Reason (required)" : "Reason (optional)";
  $("reason-hint").textContent = required
    ? "Your decision differs from the recommendation, so a reason is required for the audit log."
    : "";
}
document.querySelectorAll("input[name=final]").forEach((el) => el.addEventListener("change", updateReasonHint));

$("decision-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  showError($("decision-error"), "");
  const final = chosen();
  const reason = $("reason").value.trim();
  if (!final) return showError($("decision-error"), "Choose a decision.");
  if (reasonRequired() && !reason) return showError($("decision-error"), "A reason is required.");
  const save = $("decision-form").querySelector("button");
  const deciding = current;
  save.disabled = true; // one click, one request
  try {
    const record = await callApi(`/api/cases/${encodeURIComponent(current.case_id)}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ final_decision: final, override_reason: reason || null, clinician: reviewer }),
    });
    const overridden = record.final_decision !== record.recommended_urgency;
    if (current !== deciding) return; // the screen has moved on to another case
    decided = true;
    $("open-case").hidden = true;
    const saved = $("saved");
    saved.textContent = `Saved to the case log: ${record.final_decision}` +
      (overridden ? ` (override of ${record.recommended_urgency.replace("_", " ")})` : " (confirmed)") +
      ` by ${record.clinician} at ${record.decided_at} UTC.`;
    saved.hidden = false;
    document.querySelectorAll("input[name=final]").forEach((el) => { el.disabled = true; });
    $("reason").disabled = true;
    $("new-case").hidden = false;
  } catch (err) {
    save.disabled = false;
    showError($("decision-error"), err.message);
  }
});

function resetCase() {
  if (submitted) URL.revokeObjectURL(submitted.url);
  current = null;
  submitted = null;
  decided = true;
  $("open-case").hidden = true;
  $("announce").textContent = "";
  $("assess-form").reset();
  setPreview(null);
  $("step-result").hidden = true;
  showError($("assess-error"), "");
}
$("new-case").addEventListener("click", () => { resetCase(); window.scrollTo({ top: 0 }); });

reviewer = loadReviewer();
showReviewer();
