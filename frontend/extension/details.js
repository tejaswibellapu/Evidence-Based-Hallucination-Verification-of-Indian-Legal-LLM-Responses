
// details.js

document.addEventListener("DOMContentLoaded", async () => {
  const getElement = (...ids) => {
    for (const id of ids) {
      const element = document.getElementById(id);
      if (element) return element;
    }
    return null;
  };

  const originalClaim = getElement("originalClaim", "claimText");
  const overallVerdict = getElement("overallVerdict", "verdict");
  const overallExplanation = getElement(
    "overallExplanation",
    "explanation"
  );
  const claimsContainer = getElement(
    "claimsContainer",
    "claimsList",
    "evidenceContainer"
  );
  const emptyState = getElement("emptyState");

  const stored = await chrome.storage.local.get(
    "latestVerification"
  );

  const saved = stored.latestVerification;

  if (!saved) {
    showEmpty("No verification result found.");
    return;
  }

  const claim = saved.claim || "";
  const data = saved.data || {};

  if (originalClaim) {
    originalClaim.textContent = claim;
  }

  if (overallVerdict) {
    const verdict = data.overall_verdict || data.verdict ||
      "INSUFFICIENT_EVIDENCE";

    overallVerdict.textContent = verdict;
    overallVerdict.className =
      "verdict " + verdict.toLowerCase().replace(/[^a-z_]/g, "");
  }

  if (overallExplanation) {
    overallExplanation.textContent =
      data.overall_explanation ||
      data.explanation ||
      "No explanation available.";
  }

  if (!claimsContainer) {
    console.error("Claims container not found in details.html");
    return;
  }

  claimsContainer.innerHTML = "";

  const atomicResults = Array.isArray(data.atomic_results)
    ? data.atomic_results
    : [];

  if (atomicResults.length > 0) {
    atomicResults.forEach((item, index) => {
      const section = document.createElement("section");
      section.className = "claim-result";

      const heading = document.createElement("h3");
      heading.textContent =
        `Claim ${index + 1}: ${item.claim || item.atomic_claim || "Extracted claim"}`;

      section.appendChild(heading);

      const verdict = document.createElement("p");
      verdict.textContent =
        `Verdict: ${item.verdict || "Not available"}`;
      section.appendChild(verdict);

      const explanation = document.createElement("p");
      explanation.textContent =
        item.explanation ||
        item.reasoning ||
        "No explanation available.";
      section.appendChild(explanation);

      const evidence = item.evidence || item.passages || [];
      addEvidence(section, evidence);

      claimsContainer.appendChild(section);
    });
  } else {
    // Fallback for a response containing one overall claim.
    const section = document.createElement("section");
    section.className = "claim-result";

    const heading = document.createElement("h3");
    heading.textContent = "Verification Evidence";
    section.appendChild(heading);

    const evidence = [
      ...(Array.isArray(data.evidence) ? data.evidence : []),
      ...(Array.isArray(data.passages) ? data.passages : []),
      ...(Array.isArray(data.retrieved_passages)
        ? data.retrieved_passages
        : [])
    ];

    // Remove duplicate evidence entries.
    const uniqueEvidence = [
      ...new Map(
        evidence.map((item) => [
          JSON.stringify(item),
          item
        ])
      ).values()
    ];

    addEvidence(section, uniqueEvidence);

    if (uniqueEvidence.length === 0) {
      const message = document.createElement("p");
      message.textContent =
        "No evidence passages were returned by the backend.";
      section.appendChild(message);
    }

    claimsContainer.appendChild(section);
  }

  function addEvidence(parent, evidenceList) {
    if (!Array.isArray(evidenceList) || evidenceList.length === 0) {
      return;
    }

    const evidenceHeading = document.createElement("h4");
    evidenceHeading.textContent = "Supporting Evidence";
    parent.appendChild(evidenceHeading);

    evidenceList.forEach((evidence, index) => {
      const card = document.createElement("div");
      card.className = "evidence-card";

      const title = document.createElement("h4");
      title.textContent =
        evidence.document ||
        evidence.source ||
        `Evidence ${index + 1}`;
      card.appendChild(title);

      const quotation = document.createElement("p");
      quotation.className = "evidence-quotation";
      quotation.textContent =
        evidence.quotation ||
        evidence.text ||
        evidence.passage ||
        evidence.content ||
        evidence.snippet ||
        "No quotation available.";
      card.appendChild(quotation);

      const details = document.createElement("p");
      details.className = "evidence-details";

      const metadata = [];

      if (evidence.page !== undefined && evidence.page !== null) {
        metadata.push(`Page: ${evidence.page}`);
      }

      if (evidence.section) {
        metadata.push(`Section: ${evidence.section}`);
      }

      if (evidence.citation_status) {
        metadata.push(
          `Citation: ${evidence.citation_status}`
        );
      }

      if (evidence.relevance !== undefined) {
        metadata.push(`Relevance: ${evidence.relevance}`);
      }

      details.textContent = metadata.join(" | ");
      card.appendChild(details);

      parent.appendChild(card);
    });
  }

  function showEmpty(message) {
    if (emptyState) {
      emptyState.textContent = message;
      emptyState.classList.remove("hidden");
    } else if (claimsContainer) {
      claimsContainer.textContent = message;
    }
  }
});
