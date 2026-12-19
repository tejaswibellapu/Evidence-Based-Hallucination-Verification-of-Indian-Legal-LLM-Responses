
// popup.js

const API_URL = "http://127.0.0.1:5000";

const $ = (id) => document.getElementById(id);

async function getSelectionText() {
  try {
    const [tab] = await chrome.tabs.query({
      active: true,
      currentWindow: true
    });

    if (!tab?.id) return "";

    const result = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => window.getSelection()?.toString().trim() || ""
    });

    return result?.[0]?.result || "";
  } catch (error) {
    return "";
  }
}

function showVerdict(value) {
  const element = $("overallVerdict");
  const verdict = value || "INSUFFICIENT_EVIDENCE";

  element.textContent = verdict;
  element.className =
    "verdict " + verdict.toLowerCase().replace(/[^a-z_]/g, "");
}

function setStatus(message, isError = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", isError);
}

async function verifyClaim(claim) {
  $("verifyBtn").disabled = true;
  $("loader").classList.remove("hidden");
  $("result").classList.add("hidden");
  setStatus("Verifying claim…");

  try {
    const response = await fetch(`${API_URL}/verify`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        claim: claim,
        top_k: 10
      })
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.error || `Server error: ${response.status}`
      );
    }

    const bundle = {
      claim: claim,
      data: data,
      savedAt: Date.now()
    };

    await chrome.storage.local.set({
      latestVerification: bundle
    });

    showVerdict(data.overall_verdict);

    $("overallExplanation").textContent =
      data.overall_explanation ||
      "No explanation was provided.";

    $("result").classList.remove("hidden");
    setStatus("Verification completed.");

  } catch (error) {
    setStatus(
      `Unable to verify: ${error.message}. Make sure the Flask backend is running.`,
      true
    );
  } finally {
    $("loader").classList.add("hidden");
    $("verifyBtn").disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  const claimInput = $("claim");

  function updateCharacterCount() {
    $("charCount").textContent =
      `${claimInput.value.length} characters`;
  }

  claimInput.addEventListener("input", updateCharacterCount);

  $("clearBtn").addEventListener("click", () => {
    claimInput.value = "";
    updateCharacterCount();
    claimInput.focus();
    $("result").classList.add("hidden");
    setStatus("Enter or select a claim.");
  });

  // Automatically insert selected webpage text.
  const selectedText = await getSelectionText();

  if (selectedText) {
    claimInput.value = selectedText;
  }

  updateCharacterCount();

  $("verifyBtn").addEventListener("click", () => {
    const claim = claimInput.value.trim();

    if (!claim) {
      setStatus("Please select or enter a claim first.", true);
      return;
    }

    verifyClaim(claim);
  });

  $("viewEvidenceBtn").addEventListener("click", async () => {
    const stored = await chrome.storage.local.get(
      "latestVerification"
    );

    if (!stored.latestVerification) {
      setStatus("No verification result found.", true);
      return;
    }

    chrome.tabs.create({
      url: chrome.runtime.getURL("details.html")
    });
  });
});
