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

const CLASS_NAMES = {
  akiec: "Actinic keratosis / intraepidermal carcinoma", bcc: "Basal cell carcinoma", bkl: "Benign keratosis",
  df: "Dermatofibroma", mel: "Melanoma", nv: "Melanocytic nevus", vasc: "Vascular lesion",
};

const $ = (id) => document.getElementById(id);
let reviewer = "";
let current = null; // last /api/assess response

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
  reviewer = "";
  $("reviewer-input").value = "";
  resetCase();
  showReviewer();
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
$("image").addEventListener("change", () => setPreview($("image").files[0]));

$("assess-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  showError($("assess-error"), "");
  const file = $("image").files[0];
  if (!file) return showError($("assess-error"), "Choose an image first.");
  if (file.size > 10 * 1024 * 1024) return showError($("assess-error"), "Image is over 10 MB.");
  const form = new FormData();
  form.append("image", file);
  if ($("age").value !== "") form.append("age", $("age").value);
  if ($("site").value !== "") form.append("site", $("site").value);
  form.append("clinician", reviewer);
  const button = $("assess-button");
  button.disabled = true; button.textContent = "Assessing...";
  try {
    current = await callApi("/api/assess", { method: "POST", body: form });
    showResult(current);
  } catch (err) {
    // A file that cannot be decoded is never assessed: say so in the same words as cannot_assess.
    showError($("assess-error"), err.code === "invalid_image"
      ? `Cannot assess this file: ${err.message}. Check the file and upload it again, or refer for specialist review.`
      : err.message);
  } finally {
    button.disabled = false; button.textContent = "Assess";
  }
});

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
  $("result-image").src = previewUrl || "";

  // Plain-language reasons for the GP; rule codes and strengths go in "Model output" below.
  const shown = c2.fired_rules.filter((rule) => !(rule.kind === "floor" && !rule.applied));
  const reasons = $("reasons");
  reasons.replaceChildren();
  shown.forEach((rule) => {
    const li = document.createElement("li");
    li.textContent = rule.explanation;
    reasons.appendChild(li);
  });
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
  try {
    const record = await callApi(`/api/cases/${encodeURIComponent(current.case_id)}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ final_decision: final, override_reason: reason || null, clinician: reviewer }),
    });
    const overridden = record.final_decision !== record.recommended_urgency;
    const saved = $("saved");
    saved.textContent = `Saved to the case log: ${record.final_decision}` +
      (overridden ? ` (override of ${record.recommended_urgency.replace("_", " ")})` : " (confirmed)") +
      ` by ${record.clinician} at ${record.decided_at} UTC.`;
    saved.hidden = false;
    document.querySelectorAll("input[name=final]").forEach((el) => { el.disabled = true; });
    $("reason").disabled = true;
    $("decision-form").querySelector("button").disabled = true;
    $("new-case").hidden = false;
  } catch (err) {
    showError($("decision-error"), err.message);
  }
});

function resetCase() {
  current = null;
  $("assess-form").reset();
  setPreview(null);
  $("step-result").hidden = true;
  showError($("assess-error"), "");
}
$("new-case").addEventListener("click", () => { resetCase(); window.scrollTo({ top: 0 }); });

reviewer = loadReviewer();
showReviewer();
