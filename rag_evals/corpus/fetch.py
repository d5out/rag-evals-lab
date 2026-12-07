"""GOV.UK Content API corpus fetcher (Open Government Licence v3.0)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel

USER_AGENT = "rag-evals-lab/0.1 (educational-open-source-rag-benchmark)"
GOVUK_API_BASE = "https://www.gov.uk/api/content"

# Curated list of ~75 GOV.UK paths covering UK small business guidance:
# company registration, tax, VAT, PAYE/payroll, self-assessment, invoicing, business rates.
DEFAULT_GOVUK_PATHS: list[str] = [
    "set-up-business",
    "set-up-sole-trader",
    "set-up-limited-company",
    "limited-company-formation",
    "set-up-business-partnership",
    "running-a-limited-company",
    "company-filing-duties",
    "register-for-self-assessment",
    "self-assessment-tax-returns",
    "working-for-yourself",
    "expenses-if-youre-self-employed",
    "simplified-expenses-checker",
    "business-records-if-youre-self-employed",
    "invoicing-and-taking-payment-from-customers",
    "late-commercial-payments-interest-debt-recovery",
    "corporation-tax",
    "corporation-tax-rates",
    "pay-corporation-tax",
    "company-tax-returns",
    "first-company-accounts-and-return",
    "annual-accounts",
    "prepare-file-annual-accounts-for-limited-company",
    "confirmation-statement",
    "vat-registration",
    "how-vat-works",
    "vat-rates",
    "charge-reclaim-record-vat",
    "vat-returns",
    "vat-flat-rate-scheme",
    "vat-cash-accounting-scheme",
    "vat-annual-accounting-scheme",
    "vat-margin-schemes",
    "vat-record-keeping",
    "send-vat-return",
    "pay-vat",
    "paye-for-employers",
    "register-employer",
    "running-payroll",
    "payroll-software",
    "pay-paye-tax",
    "new-employee",
    "check-new-employee-right-to-work",
    "employee-tax-codes",
    "statutory-sick-pay",
    "statutory-maternity-pay-and-leave-employer-guide",
    "workplace-pensions-employers",
    "employing-staff",
    "employment-contracts-and-conditions",
    "national-minimum-wage-rates",
    "holiday-entitlement-rights",
    "redundancy-your-rights",
    "disciplinary-procedures-and-action-at-work",
    "business-rates",
    "apply-for-business-rate-relief",
    "small-business-rate-relief",
    "licence-finder",
    "food-business-registration",
    "intellectual-property-an-overview",
    "register-a-trademark",
    "copyright",
    "patents-an-overview",
    "data-protection-your-business",
    "uk-gdpr-guidance-and-resources",
    "health-safety-at-work-criminal-and-civil-law",
    "employers-liability-insurance",
    "business-bank-account",
    "finance-support-for-your-business",
    "importing-goods-into-the-uk",
    "export-goods",
    "eori-number",
    "capital-allowances",
    "annual-investment-allowance",
    "research-and-development-rd-tax-reliefs",
    "closing-a-limited-company",
    "stopping-being-self-employed",
]


class Document(BaseModel):
    """A fetched corpus document."""

    doc_id: str
    title: str
    url: str
    fetched_at: str
    text: str


def _extract_html_text(html: str) -> str:
    """Convert HTML fragment to clean plain text preserving section headings."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav"]):
        tag.decompose()
    lines: list[str] = []
    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = elem.get_text(" ", strip=True)
        if not text:
            continue
        if elem.name in {"h1", "h2", "h3", "h4"}:
            level = int(elem.name[1])
            lines.append(f"{'#' * level} {text}")
        elif elem.name == "li":
            lines.append(f"- {text}")
        else:
            lines.append(text)
    if not lines:
        return soup.get_text(" ", strip=True)
    return "\n\n".join(lines)


def _extract_govuk_body(payload: dict[str, Any]) -> str:
    """Extract readable text from a GOV.UK Content API JSON payload."""
    parts: list[str] = []
    title = (payload.get("title") or "").strip()
    if title:
        parts.append(f"# {title}")
    description = (payload.get("description") or "").strip()
    if description:
        parts.append(description)

    details = payload.get("details") or {}
    if isinstance(details.get("body"), str):
        parts.append(_extract_html_text(details["body"]))

    # Multi-part guides store sections in details.parts
    for part in details.get("parts") or []:
        part_title = (part.get("title") or "").strip()
        part_body = part.get("body") or ""
        if part_title:
            parts.append(f"## {part_title}")
        if part_body:
            parts.append(_extract_html_text(part_body))

    # Some transaction / step-by-step pages use introductory_paragraph / more_information
    for key in ("introductory_paragraph", "more_information", "what_you_need_to_know"):
        val = details.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(_extract_html_text(val))

    return "\n\n".join(p for p in parts if p.strip()).strip()


def fetch_govuk_corpus(
    output_path: Path = Path("data/corpus/govuk_corpus.jsonl"),
    paths: list[str] | None = None,
    rate_limit_seconds: float = 0.5,
    timeout: float = 15.0,
) -> list[Document]:
    """Fetch public guidance pages from GOV.UK Content API and write JSONL."""
    target_paths = paths or DEFAULT_GOVUK_PATHS
    output_path.parent.mkdir(parents=True, exist_ok=True)
    docs: list[Document] = []

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True) as client:
        for idx, slug in enumerate(target_paths, start=1):
            clean_slug = slug.lstrip("/")
            api_url = f"{GOVUK_API_BASE}/{clean_slug}"
            try:
                resp = client.get(api_url)
                if resp.status_code != 200:
                    continue
                payload = resp.json()
            except (httpx.HTTPError, ValueError):
                continue

            text = _extract_govuk_body(payload)
            if len(text) < 100:
                continue

            doc = Document(
                doc_id=f"doc_{len(docs) + 1:03d}",
                title=(payload.get("title") or clean_slug).strip(),
                url=f"https://www.gov.uk/{clean_slug}",
                fetched_at=datetime.now(UTC).isoformat(),
                text=text,
            )
            docs.append(doc)
            if idx < len(target_paths) and rate_limit_seconds > 0:
                time.sleep(rate_limit_seconds)

    with output_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(doc.model_dump_json() + "\n")

    return docs


def load_corpus(corpus_path: Path = Path("data/corpus/govuk_corpus.jsonl")) -> list[Document]:
    """Load documents from a JSONL corpus file."""
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    docs: list[Document] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            docs.append(Document.model_validate(json.loads(line)))
    return docs
