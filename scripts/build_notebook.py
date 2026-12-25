"""Generate and execute the GraphGuard educational walkthrough notebook."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any

import nbformat as nbf


def main() -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# GraphGuard Walkthrough: Detecting Collusive Fraud Rings with GNNs\n\n"
            "This notebook demonstrates:\n"
            "1. Generating synthetic transactions with planted **Shared-Device ATO**, "
            "**Mule Chain**, and **Merchant Collusion** rings.\n"
            "2. Warming up the sliding-window transaction graph.\n"
            "3. Scoring an incoming fraud ring transaction with **GraphSAGE + XGBoost** "
            "and inspecting its **RingExplanation**."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from datetime import UTC, datetime, timedelta\n"
            "from pathlib import Path\n\n"
            "from graphguard.api.service import GraphGuardInferenceService\n"
            "from graphguard.config import load_app_config\n"
            "from graphguard.data.generator import (\n"
            "    events_from_dataframe,\n"
            "    generate_synthetic_transactions,\n"
            "    summarize_dataset,\n"
            ")\n"
            "from graphguard.data.splitter import temporal_split\n"
            "from graphguard.models.pipeline import train_and_evaluate\n"
            "from graphguard.schemas import ChannelType, TransactionEvent"
        ),
        nbf.v4.new_code_cell(
            'cfg = load_app_config("configs/default.yaml")\n'
            "df = generate_synthetic_transactions(cfg.data)\n"
            "summary = summarize_dataset(df)\n"
            'print("Dataset Summary:", json.dumps(summary, indent=2))'
        ),
        nbf.v4.new_code_cell(
            'artifact_dir = Path("artifacts/latest")\n'
            'if not (artifact_dir / "metadata.json").exists():\n'
            "    train_and_evaluate(cfg, artifact_dir=artifact_dir)\n"
            "svc = GraphGuardInferenceService.from_artifact_dir(artifact_dir)\n"
            "splits = temporal_split(\n"
            "    df, cfg.data.train_ratio, cfg.data.val_ratio, cfg.data.test_ratio\n"
            ")\n"
            "for ev in events_from_dataframe(splits.train) + events_from_dataframe(splits.val):\n"
            "    svc.store.add_transaction(ev)\n"
            'print("Warmed graph stats:", svc.store.stats())'
        ),
        nbf.v4.new_code_cell(
            "t0 = datetime(2026, 1, 7, 16, 0, tzinfo=UTC)\n"
            "ring_events = [\n"
            "    TransactionEvent(\n"
            '        transaction_id=f"nb_ato_{k}",\n'
            "        timestamp=t0 + timedelta(minutes=k * 3),\n"
            '        account_id=f"nb_victim_{k}",\n'
            '        merchant_id="mer_0003",\n'
            '        device_id="dev_nb_attacker",\n'
            "        amount=165.0 + k * 4.0,\n"
            "        channel=ChannelType.ECOMMERCE,\n"
            "    )\n"
            "    for k in range(4)\n"
            "]\n"
            "responses = [\n"
            "    svc.score_transaction(ev, include_explanation=True) for ev in ring_events\n"
            "]\n"
            "final = responses[-1]\n"
            "print(\n"
            '    f"Scored {final.transaction_id}: risk_score={final.risk_score:.4f}, "\n'
            '    f"flagged={final.is_flagged}, latency={final.latency_ms:.2f} ms"\n'
            ")\n"
            'print("Summary:", final.explanation.summary)\n'
            "for fc in final.explanation.top_features:\n"
            '    print(f"  - {fc.feature}: value={fc.value}, contrib={fc.contribution:+.3f}")'
        ),
    ]

    ns: dict[str, Any] = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(cell["source"], ns)
            out = buf.getvalue()
            if out:
                cell["outputs"] = [nbf.v4.new_output("stream", name="stdout", text=out)]
            cell["execution_count"] = 1

    nb["cells"] = cells
    out_path = Path("notebooks/graphguard_walkthrough.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out_path))
    print(f"Wrote and executed {out_path}")


if __name__ == "__main__":
    main()
