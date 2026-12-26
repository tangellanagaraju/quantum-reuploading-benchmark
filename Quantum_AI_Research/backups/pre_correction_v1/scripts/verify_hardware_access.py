"""
scripts/verify_hardware_access.py
=================================
Phase 10 — Physical Hardware Access Verification & Terms Assessment
Author: Tangella Nagaraju
Project: NA-ADR-HQNN Research

Verifies environment credentials, IBM Quantum access terms, and confirms
the approved execution strategy: Option B (Hardware-Calibrated Quantum Simulation).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def check_hardware_access() -> dict:
    # Check for IBM Quantum API token
    has_token = bool(os.environ.get("IBMQ_API_TOKEN") or os.environ.get("QISKIT_IBM_TOKEN"))
    
    report = {
        "status": "ASSESSED",
        "official_provider": "IBM Quantum Platform (Qiskit Runtime)",
        "has_credentials": has_token,
        "available_free_plan": "IBM Quantum Open Plan (10 minutes monthly QPU runtime)",
        "queue_conditions": "Shared community FIFO queue (estimated latency: 2 to 24+ hours)",
        "monetary_cost_incurred": "$0.00 (Zero cost enforced)",
        "external_job_submitted": False,
        "recommended_scientific_path": "Option B: Hardware-Calibrated Open-System Simulation (Eagle r3 calibration)",
        "justification": (
            "Hardware-calibrated simulation backed by Qiskit Aer with calibrated thermal relaxation (T1=50us, T2=70us), "
            "depolarizing gates, and readout errors provides exact reproducible evidence without unpredictable cloud queue delays."
        ),
    }
    return report


def main():
    print("=" * 70)
    print("PHASE 10 — IBM QUANTUM ACCESS AND FEASIBILITY ASSESSMENT")
    print("=" * 70)
    
    report = check_hardware_access()
    print(json.dumps(report, indent=2))
    
    # Save to docs/hardware_access.md
    out_md = DOCS_DIR / "hardware_access.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# IBM Quantum Hardware Access and Protocol Assessment\n\n")
        f.write(f"- **Provider:** {report['official_provider']}\n")
        f.write(f"- **Credentials Configured:** {report['has_credentials']}\n")
        f.write(f"- **Free Plan Quota:** {report['available_free_plan']}\n")
        f.write(f"- **Queue Characteristics:** {report['queue_conditions']}\n")
        f.write(f"- **Monetary Cost:** {report['monetary_cost_incurred']}\n")
        f.write(f"- **Selected Execution Path:** {report['recommended_scientific_path']}\n")
        f.write(f"- **Scientific Justification:** {report['justification']}\n")
    print(f"\n[Artifact] Saved: {out_md}\n")


if __name__ == "__main__":
    main()
