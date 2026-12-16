"""One real Solar call per prompt, to record what only a live response can show.

Records: the returned model id, every response header (rate-limit names), usage fields
(cached-token key), whether strict json_schema is accepted, and whether reasoning_effort
was sent. Synthetic text only. Needs UPSTAGE_API_KEY and DURE_LLM_BUDGET_USD.

The report holds raw responses, so write it outside the repository:

    uv run python scripts/solar_live_check.py /tmp/solar-live-check.json
"""

import hmac
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from dure_mem.config import LlmSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage import llm_client
from dure_mem.infra.upstage.llm_client import (
    PINNED_MODEL_ID,
    HttpResponse,
    SolarLlm,
    urllib_transport,
)
from dure_mem.ports.ledger import LedgerRow
from dure_mem.ports.llm import ExistingKnowledgeBrief, ExtractedClaimDraft

TEXT = (
    "회의 결과: 금요일에는 배포하지 않는다. 단, 장애 대응 핫픽스는 예외로 한다. "
    "다음 회의는 월요일 10시다. 다들 수고하셨습니다."
)
# A fixed pair for the judge call, so its input does not depend on what extraction returned.
CANDIDATE = ExtractedClaimDraft("금요일에는 배포하지 않는다", "금요일에는 배포하지 않는다", ())
EXISTING = [ExistingKnowledgeBrief(7, "목요일에는 배포하지 않는다", "목요일에는 배포하지 않는다", ())]


def main(out_path: str) -> int:
    exchanges: list[dict[str, Any]] = []
    rows: list[LedgerRow] = []

    def recording(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
        resp = urllib_transport(url, headers, body, timeout)
        try:
            parsed: object = json.loads(resp.body)
        except ValueError:
            parsed = resp.body.decode(errors="replace")
        sent = json.loads(body)
        request = {k: sent.get(k) for k in ("model", "temperature", "max_tokens")}
        request["response_format"] = {
            "type": sent["response_format"]["type"],
            "name": sent["response_format"]["json_schema"]["name"],
            "strict": sent["response_format"]["json_schema"]["strict"],
        }
        request["reasoning_effort_sent"] = "reasoning_effort" in sent
        exchanges.append({"request": request, "status": resp.status, "headers": dict(resp.headers), "body": parsed})
        return resp

    run_key = os.urandom(32)  # throwaway key: this run's ledger rows go nowhere
    settings = LlmSettings.from_env()
    llm = SolarLlm(
        settings.api_key,
        budget_usd=settings.budget_usd,
        transport=recording,
        ledger=rows.append,
        prompt_hmac=lambda b: hmac.new(run_key, b, "sha256").digest(),
    )
    if llm.budget_usd is None:
        print("set DURE_LLM_BUDGET_USD for a live run", file=sys.stderr)
        return 2

    # Open the report before any paid call, so a bad path fails for free.
    with open(out_path, "w", encoding="utf-8") as f:
        scope = ScopeRef("bench-org", "team", "bench-team")
        results: dict[str, Any] = {}
        try:
            claims, unclaimed, meta = llm.extract_claims(TEXT, previous_text=None, scope=scope)
            results["extract"] = {"claims": [asdict(c) for c in claims], "unclaimed": unclaimed, "meta": asdict(meta)}
            verdict, meta = llm.compare_claim(CANDIDATE, EXISTING, scope=scope)
            results["judge"] = {"result": asdict(verdict), "meta": asdict(meta)}
        except LlmUnavailableError as e:
            results["error"] = {"reason": e.reason, "message": str(e)}

        bands = {b.id: b for b in llm_client.PRICES}
        used_bands = sorted({r.price_table_id for r in rows})
        report = {
            "ran_at": datetime.now(UTC).isoformat(),
            "requested_model": llm.model,
            "configured_pinned_id": PINNED_MODEL_ID,
            "sent_reasoning_effort": any(x["request"]["reasoning_effort_sent"] for x in exchanges),
            "results": results,
            "ledger": [{**asdict(r), "prompt_hmac": r.prompt_hmac.hex()} for r in rows],
            "spent_usd": llm.spent_usd,
            "exchanges": exchanges,
            "prices_used": [asdict(bands[i]) for i in used_bands],
        }
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps({k: report[k] for k in ("results", "spent_usd")}, ensure_ascii=False, indent=2))
    return 0 if "error" not in results else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
